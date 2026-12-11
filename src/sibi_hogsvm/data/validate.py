"""Validate a manifest CSV and report dataset composition."""
from __future__ import annotations

import sys
from pathlib import Path

from .manifest import ManifestError, read_manifest

USAGE = "usage: python -m sibi_hogsvm.data.validate <manifest.csv>"


def summarize(rows: list[dict[str, str]]) -> dict:
    return {
        "images": len(rows),
        "labels": len({row["label"] for row in rows}),
        "signers": len({row["signer_id"] for row in rows}),
    }


def validate_manifest(path: str | Path) -> dict:
    """Return manifest composition; raise ManifestError bila tidak valid."""
    return summarize(read_manifest(path))


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        summary = validate_manifest(args[0])
    except ManifestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Valid: {summary['images']} gambar")
    print(f"Kelas: {summary['labels']}")
    print(f"Penutur: {summary['signers']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
