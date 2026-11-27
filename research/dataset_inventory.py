"""Inventory local CCTV videos without changing, labeling, or redistributing them.

Usage: python -m research.dataset_inventory --root data/raw/cctv --output results/cctv_inventory.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"})
FIELDNAMES = ("relative_path", "parent_label_unverified", "file_size_bytes", "sha256")


def hash_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(root: Path) -> list[dict[str, str | int]]:
    """Record files deterministically; folder-based labels are NOT ground truth."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    records = []
    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix().lower()):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        # Symlinks could escape the dataset root; do not follow or hash them.
        if path.is_symlink() or root.resolve() not in path.resolve().parents:
            continue
        rel = path.relative_to(root).as_posix()
        records.append({
            "relative_path": rel,
            "parent_label_unverified": path.parent.name if path.parent != root else "",
            "file_size_bytes": path.stat().st_size,
            "sha256": hash_file(path),
        })
    return records


def write_inventory(rows: list[dict[str, str | int]], output: Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Dataset root folder")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path")
    args = parser.parse_args(argv)
    rows = inventory(args.root)
    write_inventory(rows, args.output)
    print(f"Inventoried {len(rows)} videos. Saved {args.output}")
    if not rows:
        print("WARNING: No supported video files found; verify extraction layout.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
