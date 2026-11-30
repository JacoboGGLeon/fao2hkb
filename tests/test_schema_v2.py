import csv
import io
import json
import zipfile
from pathlib import Path

import pytest
from fao2hkb.config import HKBConfig
from fao2hkb.pipeline import FAO2HKBPipeline
from fao2hkb.schemas import make_series_key_sha256
from fao2hkb.reproducibility import validate_hkb_jsonl

FIELDS = [
    "Area Code",
    "Area",
    "Item Code",
    "Item",
    "Element Code",
    "Element",
    "Unit",
    "Year",
    "Value",
    "Source Code",
    "Source",
    "Flag",
    "Note",
]
BASE = [
    "002",
    "Afghanistan",
    "5066",
    "Burning - Crop residues",
    "7225",
    "Emissions (CH4)",
    "kt",
    "2005",
    "3.475200",
    "3050",
    "FAO TIER 1",
    "E",
    "original",
]


def setup_pipe(tmp_path, rows, *, source=True):
    cfg = HKBConfig.model_validate(
        {
            "run": {"output_root": str(tmp_path), "run_id": "test"},
            "sources": [
                {
                    "table": 1,
                    "url": "https://example.invalid/gt.zip",
                    "meta": {
                        "Domain": "Climate",
                        "Sub_domain": "Totals",
                        "Domain_table": "GT",
                    },
                }
            ],
            "packaging": {"tar_gz": False},
            "reproducibility": {"record_env": False, "record_pip_freeze": False},
        }
    )
    pipe = FAO2HKBPipeline(cfg)
    fields = (
        FIELDS if source else [f for f in FIELDS if f not in ("Source Code", "Source")]
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(fields)
    for row in rows:
        writer.writerow(
            row if source else [v for f, v in zip(FIELDS, row) if f in fields]
        )
    with zipfile.ZipFile(pipe.raw_dir / "table_01__gt.zip", "w") as z:
        z.writestr("data.csv", buf.getvalue())
    return pipe


def read(path):
    return [
        json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
    ]


def test_two_sources_precision_and_provenance(tmp_path):
    second = BASE.copy()
    second[8:11] = ["10.07", "3051", "UNFCCC"]
    pipe = setup_pipe(tmp_path, [BASE, second])
    out = pipe.build_hkb_jsonl(pipe.load_normalized_faostat())
    assert out["counts"] == {"domains": 1, "series": 2, "records": 2}
    series = read(out["series_jsonl"])
    records = read(out["records_jsonl"])
    assert {s["dims"]["Source_code"] for s in series} == {"3050", "3051"}
    assert {s["dims"]["Area_code"] for s in series} == {"002"}
    assert {r["Value"] for r in records} == {"3.475200", "10.07"}
    assert {r["provenance"][0]["row_number"] for r in records} == {1, 2}
    assert all(r["Flag"] == "E" and r["Note"] == "original" for r in records)
    assert validate_hkb_jsonl(
        out["domain_jsonl"], out["series_jsonl"], out["records_jsonl"]
    ).ok


def test_conflicts_and_exact_duplicates(tmp_path):
    other = BASE.copy()
    other[8] = "9.5"
    pipe = setup_pipe(tmp_path, [BASE, BASE, other])
    out = pipe.build_hkb_jsonl(pipe.load_normalized_faostat())
    records = read(out["records_jsonl"])
    manifest = json.loads((pipe.run_dir / "manifest.json").read_text())
    assert len(records) == 2 and all(r["status"] == "conflict" for r in records)
    assert sorted(len(r["provenance"]) for r in records) == [1, 2]
    assert manifest["audit"]["exact_duplicates_removed"] == 1
    assert manifest["audit"]["conflict_periods"] == 1


def test_no_source_and_null_value(tmp_path):
    row = BASE.copy()
    row[8] = ""
    pipe = setup_pipe(tmp_path, [row], source=False)
    out = pipe.build_hkb_jsonl(pipe.load_normalized_faostat())
    assert read(out["records_jsonl"])[0]["Value"] is None
    assert read(out["series_jsonl"])[0]["dims"]["Source_code"] == ""
    assert (
        json.loads((pipe.run_dir / "manifest.json").read_text())["sources"][0][
            "source_dimension"
        ]
        is False
    )


def test_code_identity_survives_label_change():
    l3 = {"Domain": "Climate", "Sub_domain": "Totals", "Domain_table": "GT"}
    dims = {
        "Area": "Old name",
        "Area_code": "002",
        "Item_code": "1",
        "Element_code": "2",
        "Unit": "kt",
        "Source_code": "3050",
    }
    key = make_series_key_sha256(l3, dims)
    assert make_series_key_sha256(l3, {**dims, "Area": "New name"}) == key
    assert make_series_key_sha256(l3, {**dims, "Source_code": "3051"}) != key
    assert make_series_key_sha256(l3, {**dims, "Area_code": "2"}) != key


@pytest.mark.parametrize(
    "column,value", [(7, "2005.5"), (8, "garbage"), (8, "NaN"), (8, "Infinity")]
)
def test_invalid_observations_fail_closed(tmp_path, column, value):
    row = BASE.copy()
    row[column] = value
    pipe = setup_pipe(tmp_path, [row])
    with pytest.raises(ValueError, match="Invalid observation"):
        pipe.build_hkb_jsonl(pipe.load_normalized_faostat())
    assert not (pipe.run_dir / "manifest.json").exists()


def test_flags_are_not_deduplicated(tmp_path):
    row = BASE.copy()
    row[-2] = "A"
    pipe = setup_pipe(tmp_path, [BASE, row])
    out = pipe.build_hkb_jsonl(pipe.load_normalized_faostat())
    records = read(out["records_jsonl"])
    assert len(records) == 2 and all(r["status"] == "ok" for r in records)


def test_deterministic_snapshot_and_hashes(tmp_path):
    pipe = setup_pipe(tmp_path, [BASE])
    frame = pipe.load_normalized_faostat()
    first = pipe.build_hkb_jsonl(frame)
    manifest = json.loads((pipe.run_dir / "manifest.json").read_text())
    second = pipe.build_hkb_jsonl(frame)
    assert first["snapshot_id"] == second["snapshot_id"]
    assert (
        manifest["files"]
        == json.loads((pipe.run_dir / "manifest.json").read_text())["files"]
    )


def test_validator_rejects_wrong_observation_domain(tmp_path):
    pipe = setup_pipe(tmp_path, [BASE])
    out = pipe.build_hkb_jsonl(pipe.load_normalized_faostat())
    path = Path(out["records_jsonl"])
    row = read(path)[0]
    row["identity"]["domain_key"] = "sha256:wrong"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert not validate_hkb_jsonl(
        out["domain_jsonl"], out["series_jsonl"], out["records_jsonl"]
    ).ok


def test_subset_has_distinct_snapshot_id(tmp_path):
    second = BASE.copy()
    second[7] = "2006"
    pipe = setup_pipe(tmp_path, [BASE, second])
    frame = pipe.load_normalized_faostat()
    full = pipe.build_hkb_jsonl(frame)
    subset = pipe.build_hkb_jsonl(frame.iloc[:1])
    assert full["snapshot_id"] != subset["snapshot_id"]


def test_embeddings_preserve_v2_evidence(tmp_path, monkeypatch):
    import numpy as np
    import fao2hkb.embed

    class FakeEmbedder:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, normalize=False):
            return np.ones((len(texts), 3), dtype=np.float32)

    monkeypatch.setattr(fao2hkb.embed, "Embedder", FakeEmbedder)
    pipe = setup_pipe(tmp_path, [BASE])
    pipe.cfg.embeddings.enabled = True
    out = pipe.build_hkb_jsonl(pipe.load_normalized_faostat())
    assert read(out["series_jsonl"])[0]["embedding_meta"]["embedding_dim"] == 3
    assert read(out["records_jsonl"])[0]["Value"] == "3.475200"
