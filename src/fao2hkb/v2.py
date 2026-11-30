"""Schema 2 builder. No source selection or last-row-wins deduplication."""

from __future__ import annotations

import json
import math
import hashlib
from decimal import Decimal, InvalidOperation
from importlib.metadata import version, PackageNotFoundError

from . import schemas
from .utils import now_utc_iso, sha256_file, write_json, slug


def build_snapshot(pipe, frame):
    from .pipeline import _find_col, _series_stats

    cfg = pipe.cfg
    required = [
        "__source_file_id__",
        "__archive_member__",
        "__row_number__",
        "__raw_signature__",
    ]
    if any(c not in frame for c in required):
        raise ValueError(
            "Schema 2 requires source provenance; use load_normalized_faostat()"
        )
    if frame.empty:
        raise ValueError("Cannot build an empty snapshot")
    df = frame.copy()
    columns = {
        name: _find_col(df, getattr(cfg.build, name.lower() + "_col"))
        for name in ("Area", "Item", "Element", "Unit", "Year", "Value")
    }
    # Codes are identity inputs regardless of the legacy include_codes/drop settings.
    for name in ("Area", "Item", "Element", "Source"):
        code = next((c for c in df if c.lower() == (name + " Code").lower()), None)
        label = columns.get(name) or next(
            (c for c in df if c.lower() == name.lower()), None
        )
        df["__" + name + "_code"] = df[code].map(schemas._to_clean_str) if code else ""
        df["__" + name + "_label"] = (
            df[label].map(schemas._to_clean_str) if label else ""
        )
        # A present-but-empty code falls back to the label, explicitly in the key.
        df["__" + name + "_identity"] = [
            "code:" + c if c else "label:" + label if label else ""
            for c, label in zip(df["__" + name + "_code"], df["__" + name + "_label"])
        ]
        if name != "Source" and (df["__" + name + "_identity"] == "").any():
            raise ValueError(f"Missing identity for {name}")
    sources = []
    for source in cfg.sources:
        path = (
            pipe.raw_dir
            / f"table_{source.table:02d}__{slug(str(source.meta.get('Domain_table', 'faostat')))}.zip"
        )
        if not path.exists():
            raise ValueError(f"Missing original source archive: {path}")
        digest = sha256_file(path)
        sources.append(
            {
                "source_file_id": digest,
                "url": source.url,
                "sha256": digest,
                "filename": path.name,
                "bytes": path.stat().st_size,
                "meta": source.meta,
                "table_code": source.table_code or str(source.table),
                "source_dimension": bool(
                    (
                        df.loc[df["__source_file_id__"] == digest, "__Source_identity"]
                        != ""
                    ).any()
                ),
            }
        )
    sources.sort(key=lambda s: (s["table_code"], s["source_file_id"]))
    membership = hashlib.sha256()
    for file_id, member, row_number, signature in df[required].itertuples(
        index=False, name=None
    ):
        membership.update(
            json.dumps(
                [file_id, member, int(row_number), signature], separators=(",", ":")
            ).encode("utf-8")
        )
        membership.update(b"\n")
    selection_sha256 = membership.hexdigest()
    snapshot_id = schemas._sha256_prefixed(
        {
            "schema_version": "2.0",
            "sources": sources,
            "build": cfg.build.model_dump(),
            "selection_sha256": selection_sha256,
        }
    )
    domains = {}
    counts = {"domains": 0, "series": 0, "records": 0}
    audit = {
        "source_rows": len(df),
        "exact_duplicates_removed": 0,
        "conflict_periods": 0,
        "conflict_observations": 0,
        "filtered_observations": 0,
    }
    group_cols = (
        ["Table_code"]
        + ["__" + n + "_identity" for n in ("Area", "Item", "Element", "Source")]
        + [columns["Unit"]]
    )
    paths = {
        name: pipe.data_dir / (name + ".jsonl")
        for name in ("DOMAIN", "SERIES", "RECORDS")
    }
    # Staged files avoid presenting a partial build as completed output.
    staged = {name: path.with_suffix(".jsonl.part") for name, path in paths.items()}
    with (
        staged["SERIES"].open("w", encoding="utf-8") as sf,
        staged["RECORDS"].open("w", encoding="utf-8") as rf,
    ):
        for _, group in df.groupby(group_cols, dropna=False, sort=True):
            first = group.iloc[0]
            l3 = {
                k: schemas._to_clean_str(first[k])
                for k in ("Table_code", "Domain", "Sub_domain", "Domain_table")
            }
            dk = schemas.make_domain_key_sha256(l3)
            dims = {"Unit": schemas._to_clean_str(first[columns["Unit"]])}
            for name in ("Area", "Item", "Element", "Source"):
                dims[name] = first["__" + name + "_label"]
                dims[name + "_code"] = first["__" + name + "_code"]
            sk = schemas.make_series_key_sha256(l3, dims)
            records = {}
            signatures = {}
            for row in group.to_dict("records"):
                try:
                    year = Decimal(str(row[columns["Year"]]))
                    if not year.is_finite() or year != year.to_integral_value():
                        raise ValueError("Invalid annual year")
                    year = int(year)
                    text = schemas._to_clean_str(row[columns["Value"]])
                    value = str(Decimal(text)) if text else None
                    if value is not None and (
                        not Decimal(value).is_finite()
                        or not math.isfinite(float(value))
                    ):
                        raise ValueError("Non-finite value")
                except (ValueError, InvalidOperation, OverflowError) as exc:
                    raise ValueError(
                        f"Invalid observation at {row['__source_file_id__']}:{row['__row_number__']}"
                    ) from exc
                provenance = {
                    "source_file_id": row["__source_file_id__"],
                    "archive_member": row["__archive_member__"],
                    "row_number": int(row["__row_number__"]),
                }
                signature = row["__raw_signature__"]
                if signature in signatures:
                    signatures[signature]["provenance"].append(provenance)
                    audit["exact_duplicates_removed"] += 1
                    continue
                observation = schemas.ObservationL1Entry(
                    observation_id=schemas._sha256_prefixed(
                        {"snapshot": snapshot_id, **provenance}
                    ),
                    snapshot_id=snapshot_id,
                    identity=schemas.RecordsIdentity(domain_key=dk, series_key=sk),
                    Year=year,
                    Value=value,
                    Flag=schemas._to_clean_str(row.get("Flag")) or None,
                    Note=schemas._to_clean_str(row.get("Note")) or None,
                    provenance=[provenance],
                ).model_dump()
                signatures[signature] = observation
                records.setdefault(year, []).append(observation)
            observations = [r for year in sorted(records) for r in records[year]]
            values = [
                float(r["Value"]) if r["Value"] is not None else None
                for r in observations
            ]
            stats = _series_stats(values)
            zeros = values.count(0)
            nulls = values.count(None)
            filters = cfg.build.filters
            if (
                len(records) < filters.min_points
                or (
                    filters.drop_if_zeros_pct_gte is not None
                    and zeros / max(1, len(values) - nulls)
                    >= filters.drop_if_zeros_pct_gte
                )
                or (
                    filters.drop_constant
                    and stats["variance"] is not None
                    and stats["variance"] <= 1e-12
                )
            ):
                audit["filtered_observations"] += len(observations)
                continue
            for candidates in records.values():
                # Flag/note variants remain distinct; numerical disagreement is a conflict.
                if (
                    len(
                        {
                            Decimal(r["Value"]) if r["Value"] is not None else None
                            for r in candidates
                        }
                    )
                    > 1
                ):
                    audit["conflict_periods"] += 1
                    audit["conflict_observations"] += len(candidates)
                    for r in candidates:
                        r["status"] = "conflict"
            domains[dk] = l3
            series = schemas.SeriesL2Entry(
                identity=schemas.SeriesIdentity(domain_key=dk, series_key=sk),
                dims=dims,
                description=schemas.SeriesDescription(
                    string=schemas.build_series_description_string(
                        l3, dims, include_codes=True
                    )
                ),
                properties=schemas.SeriesProperties(
                    year_min=min(records),
                    year_max=max(records),
                    n_members=len(observations),
                    zeros=zeros,
                    nulls=nulls,
                    **stats,
                ),
                embedding_meta=schemas.EmbeddingMeta(),
            ).model_dump()
            sf.write(json.dumps(series, ensure_ascii=False, allow_nan=False) + "\n")
            for observation in observations:
                rf.write(
                    json.dumps(observation, ensure_ascii=False, allow_nan=False) + "\n"
                )
            counts["series"] += 1
            counts["records"] += len(observations)
    with staged["DOMAIN"].open("w", encoding="utf-8") as f:
        for dk, l3 in sorted(domains.items()):
            card = schemas.DomainL3Entry(
                identity=schemas.DomainIdentity(domain_key=dk),
                dims=l3,
                description=schemas.DomainDescription(
                    string=schemas.build_domain_description_string(l3)
                ),
                embedding_meta=schemas.EmbeddingMeta(),
            )
            f.write(card.model_dump_json() + "\n")
    counts["domains"] = len(domains)
    if cfg.embeddings.enabled:
        from .embed import Embedder

        embedder = Embedder(
            cfg.embeddings.model_name,
            device=cfg.embeddings.device,
            batch_size=cfg.embeddings.batch_size,
        )
        for level, name in (("l3", "DOMAIN"), ("l2", "SERIES")):
            if level not in cfg.embeddings.levels:
                continue
            cards = [
                json.loads(line)
                for line in staged[name].read_text(encoding="utf-8").splitlines()
            ]
            vectors = pipe._encode_embeddings(
                level,
                [c["description"]["string"] for c in cards],
                embedder,
                normalize=cfg.embeddings.l2_normalize,
            )
            with staged[name].open("w", encoding="utf-8") as f:
                for card, vector in zip(cards, vectors):
                    card["description"]["embedding"] = vector.tolist()
                    card["embedding_meta"].update(
                        embedding_model=cfg.embeddings.model_name,
                        embedding_dim=len(vector),
                    )
                    f.write(
                        json.dumps(card, ensure_ascii=False, allow_nan=False) + "\n"
                    )
    for name, path in paths.items():
        staged[name].replace(path)
    try:
        generator_version = version("fao2hkb")
    except PackageNotFoundError:
        generator_version = "0.2.0rc1"
    manifest = {
        "schema_version": "2.0",
        "snapshot_id": snapshot_id,
        "run_id": cfg.run.run_id,
        "created_utc": now_utc_iso(),
        "generator": {"name": "fao2hkb", "version": generator_version},
        "selection_sha256": selection_sha256,
        "sources": sources,
        "counts": counts,
        "audit": audit,
        "files": {
            p.name: {
                "path": str(p),
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in paths.values()
        },
    }
    write_json(pipe.run_dir / "manifest.json", manifest)
    tar_path = str(pipe._tar_gz_one()) if cfg.packaging.tar_gz else None
    return {
        "run_dir": str(pipe.run_dir),
        "data_dir": str(pipe.data_dir),
        "domain_jsonl": str(paths["DOMAIN"]),
        "series_jsonl": str(paths["SERIES"]),
        "records_jsonl": str(paths["RECORDS"]),
        "tar_gz": tar_path,
        "counts": counts,
        "snapshot_id": snapshot_id,
    }
