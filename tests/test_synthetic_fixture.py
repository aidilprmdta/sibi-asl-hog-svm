import csv
import subprocess
import sys

from sibi_hogsvm.data.manifest import read_manifest


def test_synthetic_generator_creates_576_rows(tmp_path):
    script = "tests/fixtures/generate_synthetic.py"
    result = subprocess.run(
        [
            sys.executable,
            script,
            "--out",
            str(tmp_path),
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Gambar: 576" in result.stdout

    rows = read_manifest(tmp_path / "manifest.csv")
    assert len(rows) == 576
    assert len(set(row["label"] for row in rows)) == 24
    assert set(row["signer_id"] for row in rows) == {
        "signer_0",
        "signer_1",
        "signer_2",
    }
    with (tmp_path / "manifest.csv").open(
        "r", encoding="utf-8", newline=""
    ) as fh:
        assert len(list(csv.DictReader(fh))) == 576
