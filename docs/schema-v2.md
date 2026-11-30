# Artifact schema 2.0

The Python package uses release version `0.2.0rc1`; the data schema is `2.0`.

## L3 — DOMAIN.jsonl

Existing domain-card envelope (`identity`, `dims`, `description`, `embedding_meta`).
`dims.Table_code` identifies the table. Set `sources[].table_code` to official
codes such as `GT` and `QI`; older configs fall back to their numeric `table`.
Domain keys hash provider FAOSTAT and table code. Domain labels are descriptive.

## L2 — SERIES.jsonl

Existing series-card envelope. `dims` contains Area, Item, Element, Unit, Source
and Area_code, Item_code, Element_code, Source_code. All codes are strings and
retain leading zeros. Codes are retained regardless of legacy `include_codes`.
The SHA-256 identity payload contains schema version, domain key, each dimension's
code (or an explicitly tagged label fallback), Unit and source code. Absent source
is represented as null in the hash payload and empty Source/Source_code in the
card. The manifest states whether each input has a source dimension. Label
changes do not change keys when codes exist. Different code systems must not be
mixed: these fields refer to the FAOSTAT native Code columns, not M49/CPC.

Canonical hashing uses UTF-8 JSON, sorted keys, compact separators, no ASCII
escaping, stripped strings. No numeric coercion is applied to codes.

## L1 — RECORDS.jsonl

One `kind: observation` object per observation, not one bundle per series:

```json
{
  "kind": "observation",
  "schema_version": "2.0",
  "observation_id": "sha256:<digest>",
  "snapshot_id": "sha256:<digest>",
  "identity": {"domain_key": "sha256:<digest>", "series_key": "sha256:<digest>"},
  "Year": 2005,
  "Value": "3.475200",
  "Flag": "E",
  "Note": null,
  "status": "ok",
  "provenance": [{"source_file_id": "<archive sha256>", "archive_member": "data.csv", "row_number": 1}]
}
```

`row_number` is the one-based logical CSV data record, excluding the header; it is
not a physical line number when fields contain line breaks. Value is finite
 decimal text or null; empty cells are null. Invalid values/years fail the build.
Source rows are read as text to preserve code and value precision.

Exact duplicates mean equality of all original parsed CSV columns, before
metadata injection (not byte equality). They coalesce within an identity, retaining
every provenance reference. Different flags/notes remain distinct. Multiple
numerically different values at the same identity/year are retained with
`status: conflict`; a null versus a number also conflicts. No preference for FAO
or UNFCCC is implied. Plotting refuses ambiguous annual observations.

Observation IDs hash snapshot ID and the first original file/member/record
reference. Snapshot IDs hash schema version, sorted source descriptors (including
archive checksums and table metadata), build configuration and the ordered
input-record membership digest. Subsets therefore receive distinct snapshot IDs. Thus a changed
archive or transformation configuration produces a different snapshot ID.

## Manifest and migration

The manifest records schema/package versions, sources, checksums, output counts,
exact duplicate reductions, conflicts and explicit filter exclusions. Raw archives
are kept locally; packaging them depends on `packaging.include_raw`.
`counts.records` counts retained observations, including conflicts; `n_members`
has that same meaning for a series, rather than counting distinct years.

Use a new `run_id`. Regenerate from raw archives; do not rewrite legacy JSONL as
v2. The historical notebook remains a v1 construction artifact. Existing YAML drop
regex/dims_l2 options are legacy settings: v2 uses its fixed identity/evidence
contract and does not drop those columns. Series filters still apply and record
excluded observation counts. Missing/unresolved retrieval states belong in the
benchmark results, not in the corpus as fabricated rows.
