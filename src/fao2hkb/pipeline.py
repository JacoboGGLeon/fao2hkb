from __future__ import annotations

import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import HKBConfig, resolve_run_dir
from .download import download_file
from .embed import Embedder
from .storage import LocalBackend, StorageBackend
from . import schemas
from .utils import sha256_file, set_seeds, slug, write_jsonl
from .execution import ExecutionTracker, tracked


# -------------------------
# Core pipeline
# -------------------------


def _infer_csv_inside_zip(zip_path: Path) -> str:
    import zipfile

    with zipfile.ZipFile(zip_path, "r") as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError(f"No CSV found inside zip: {zip_path}")
        # Prefer the largest CSV (often the main file)
        names.sort(key=lambda n: z.getinfo(n).file_size, reverse=True)
        return names[0]


def _read_csv_from_zip(zip_path: Path) -> pd.DataFrame:
    import zipfile

    csv_name = _infer_csv_inside_zip(zip_path)
    with zipfile.ZipFile(zip_path, "r") as z:
        with z.open(csv_name) as f:
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
    return df


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # strip whitespace in column names
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _find_col(df: pd.DataFrame, desired: str) -> str:
    # case-insensitive match
    desired_l = desired.strip().lower()
    for c in df.columns:
        if str(c).strip().lower() == desired_l:
            return c
    raise KeyError(f"Column not found: {desired} (available: {list(df.columns)[:20]}...)")


def _safe_float(x: Any) -> Optional[float]:
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    try:
        return float(x)
    except Exception:
        return None


def _safe_int(x: Any) -> Optional[int]:
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    try:
        return int(float(x))
    except Exception:
        return None


def _series_stats(values: List[Optional[float]]) -> Dict[str, Any]:
    arr = np.array([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return dict(min=None, max=None, mean=None, median=None, variance=None, entropy=None)
    # entropy: histogram-based (simple, robust)
    try:
        hist, _ = np.histogram(arr, bins=min(20, max(2, int(np.sqrt(arr.size)))))
        p = hist / (hist.sum() + 1e-12)
        ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    except Exception:
        ent = None
    return dict(
        min=float(np.min(arr)),
        max=float(np.max(arr)),
        mean=float(np.mean(arr)),
        median=float(np.median(arr)),
        variance=float(np.var(arr)),
        entropy=ent,
    )


@dataclass
class BuildOutput:
    run_dir: str
    data_dir: str
    domain_jsonl: str
    series_jsonl: str
    records_jsonl: str
    tar_gz: Optional[str] = None
    counts: Dict[str, int] = None  # type: ignore


class FAO2HKBPipeline:
    """Drive-agnostic FAOSTAT Bulk Download → HKB generator."""

    def __init__(self, cfg: HKBConfig, storage: Optional[StorageBackend] = None, *, execution: bool = False):
        self.cfg = cfg
        self.storage: StorageBackend = storage or LocalBackend()

        set_seeds(cfg.run.seed)

        self.run_dir = resolve_run_dir(cfg)
        self.raw_dir = self.run_dir / cfg.io.raw_dir
        self.work_dir = self.run_dir / cfg.io.work_dir
        self.artifacts_dir = self.run_dir / cfg.io.artifacts_dir
        self.data_dir = self.artifacts_dir / "data"
        self.repro_dir = self.artifacts_dir / "_repro"

        for p in [self.raw_dir, self.work_dir, self.data_dir, self.repro_dir]:
            self.storage.mkdir(p)


        # Optional execution timeline (written under <run_dir>/work/execution/ when enabled)
        self.exec = ExecutionTracker(self.work_dir, enabled=bool(execution), run_id=str(cfg.run.run_id))
        if self.exec.enabled:
            self.exec.mark("pipeline.init", run_dir=str(self.run_dir))
        # Persist resolved config for auditability
        self.storage.write_bytes(
            self.run_dir / "config.resolved.yaml",
            _yaml_dump(cfg).encode("utf-8"),
        )

    # -------------------------
    # Download
    # -------------------------


    @tracked(
        "download.table",
        meta=lambda a, k: {"table": getattr(a[1], "table", None), "url": getattr(a[1], "url", None)},
    )
    def _download_one_source(self, s: Any, *, overwrite: bool) -> str:
        name = f"table_{s.table:02d}__{slug(str(s.meta.get('Domain_table', 'faostat')))}.zip"
        dst = self.raw_dir / name
        download_file(s.url, dst, overwrite=overwrite)
        return str(dst)

    @tracked(
        "load.table",
        meta=lambda a, k: {"table": getattr(a[1], "table", None)},
    )
    def _load_one_source(self, s: Any) -> pd.DataFrame:
        name = f"table_{s.table:02d}__{slug(str(s.meta.get('Domain_table', 'faostat')))}.zip"
        zip_path = self.raw_dir / name
        if not zip_path.exists():
            raise FileNotFoundError(f"Missing source zip (run download_data first): {zip_path}")
        df = _read_csv_from_zip(zip_path)
        df = _normalize_columns(df)
        original_columns = list(df.columns)
        signatures = [
            schemas._sha256_prefixed(dict(zip(original_columns, row)))
            for row in df.itertuples(index=False, name=None)
        ]
        df["__source_file_id__"] = sha256_file(zip_path)
        df["__archive_member__"] = _infer_csv_inside_zip(zip_path)
        df["__row_number__"] = range(1, len(df) + 1)
        df["__raw_signature__"] = signatures
        for k, v in (s.meta or {}).items():
            df[k] = v
        df["Table_code"] = s.table_code or str(s.table)
        df["__source_table__"] = s.table
        df["__source_url__"] = s.url
        return df

    @tracked(
        "embeddings.encode",
        meta=lambda a, k: {"level": a[1], "n_texts": len(a[2]) if len(a) > 2 and a[2] is not None else 0},
    )
    def _encode_embeddings(self, level: str, texts: List[str], emb: Embedder, *, normalize: bool) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return emb.encode(texts, normalize=bool(normalize))

    @tracked(
        "artifacts.write_jsonl",
        meta=lambda a, k: {"path": str(a[1]), "n_rows": len(a[2]) if len(a) > 2 and a[2] is not None else 0},
    )
    def _write_jsonl(self, path: Path, rows: List[Dict[str, Any]]) -> None:
        write_jsonl(path, rows)

    @tracked("download_data")
    def download_data(self, overwrite: bool = False) -> List[str]:
        out_paths = []
        for s in self.cfg.sources:
            out_paths.append(self._download_one_source(s, overwrite=overwrite))
        return out_paths
    @tracked("load_normalized_faostat")
    def load_normalized_faostat(self) -> pd.DataFrame:
        """Load all selected normalized FAOSTAT tables into one DataFrame."""
        frames = []
        for s in self.cfg.sources:
            frames.append(self._load_one_source(s))
        if not frames:
            return pd.DataFrame()
        df_all = pd.concat(frames, ignore_index=True)
        return df_all
    @tracked("build_hkb_jsonl")
    def build_hkb_jsonl(self, df_all: pd.DataFrame) -> Dict[str, Any]:
        from .v2 import build_snapshot
        return build_snapshot(self, df_all)

    @tracked("_tar_gz_one")
    def _tar_gz_one(self) -> Path:
        cfg = self.cfg
        tar_path = self.run_dir / f"{cfg.run.run_id}.tar.gz"
        # Always package artifacts + config + manifest
        with tarfile.open(tar_path, "w:gz") as tar:
            tar.add(self.run_dir / "config.resolved.yaml", arcname="config.resolved.yaml")
            tar.add(self.run_dir / "manifest.json", arcname="manifest.json")
            tar.add(self.artifacts_dir, arcname="artifacts")
            if cfg.packaging.include_raw:
                tar.add(self.raw_dir, arcname="raw")
        return tar_path


def _yaml_dump(cfg: HKBConfig) -> str:
    # avoid importing yaml at runtime in hot loop
    try:
        import yaml

        return yaml.safe_dump(cfg.model_dump(), sort_keys=False, allow_unicode=True)
    except Exception:
        return json.dumps(cfg.model_dump(), ensure_ascii=False, indent=2)
