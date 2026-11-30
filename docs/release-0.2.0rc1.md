# Release 0.2.0rc1

Package version: `0.2.0rc1`. Artifact schema: `2.0`.

## Changes

- Source-aware series identities, preferring FAOSTAT codes over labels.
- One observation per JSONL line, with decimal text, flags, notes and original CSV references.
- Identical source rows coalesce with all provenance references retained.
- Conflicting values remain separate and are marked; no last-row-wins selection.
- Source archive hashes, snapshot identity and transformation counts in the manifest.
- Legacy record bundles remain readable by the validator and plotting helper.
- Fixed a pre-existing syntax error in the optional extras package initializer.

## Migration

Regenerate from the original archives into a **new run directory**. A v1 HKB cannot
recover discarded sources or flags. Preserve old snapshots and their manifests.
See [schema-v2.md](schema-v2.md). The published construction notebook is historical
and describes the old schema; its output must not be mixed with schema 2 artifacts.

## Local validation

```sh
python -m pip install -e '.[dev]' build twine
python -m pytest -q
python -m build
python -m twine check dist/*
```

## Validation evidence

- 13 automated tests passed on Python 3.14 locally, including an installed-wheel run.
- Wheel and sdist passed `twine check`.
- Actual GT/QI rice subset: 49,566 source rows, 891 series, 2 contexts;
  source/output multisets matched across table, codes, source, unit, year and value.
  Output checksums and schema/link validation passed. See [report](validation-0.2.0rc1.json).
- Full-corpus v2 regeneration, real embedding inference and the CI Python matrix
  have not been executed locally. The real smoke test uses existing raw archives;
  it does not establish equivalence with the Zenodo publication.

## First publication

1. Review and merge the schema change and workflows on GitHub.
2. Configure a pending Trusted Publisher in the owner's PyPI account:
   project `fao2hkb`, owner `JacoboGGLeon`, repository `fao2hkb`,
   workflow `publish.yml`, environment `pypi`.
3. Create the GitHub environment `pypi` and select its release review rules.
4. Create tag `v0.2.0rc1` on the reviewed commit and publish a GitHub prerelease.
5. The workflow checks tag/version, tests, builds and publishes via OIDC.
6. Verify installation in a fresh environment with
   `python -m pip install --pre fao2hkb==0.2.0rc1`.

No API token is required for Trusted Publishing. Publishing a GitHub release triggers
a public PyPI upload; do it only after reviewing the candidate.

Official setup: https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/
