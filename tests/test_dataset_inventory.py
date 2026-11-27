import csv
from pathlib import Path

import pytest

from research.dataset_inventory import inventory, write_inventory


def test_inventory_only_video_files_and_sha256(tmp_path: Path):
    root = tmp_path / "source"
    fall = root / "fall"
    fall.mkdir(parents=True)
    (fall / "clip1.MP4").write_bytes(b"video bytes")
    (fall / "notes.txt").write_text("not a video", encoding="utf-8")
    (root / "walk").mkdir()
    (root / "walk" / "b.avi").write_bytes(b"other video")
    rows = inventory(root)
    assert [r["relative_path"] for r in rows] == ["fall/clip1.MP4", "walk/b.avi"]
    assert rows[0]["parent_label_unverified"] == "fall"
    assert len(rows[0]["sha256"]) == 64
    assert rows[0]["file_size_bytes"] == len(b"video bytes")


def test_csv_generation(tmp_path: Path):
    path = tmp_path / "results" / "inventory.csv"
    write_inventory([{"relative_path": "fall/a.mp4",
                      "parent_label_unverified": "fall",
                      "file_size_bytes": 4,
                      "sha256": "a" * 64}], path)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["relative_path"] == "fall/a.mp4"


def test_missing_source_is_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        inventory(tmp_path / "missing")
