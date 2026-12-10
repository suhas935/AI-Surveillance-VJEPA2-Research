"""Fine-tune a YOLO detector on a licensed, YOLO-formatted firearm/knife dataset."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from research.weapon_detection import WeaponDetector


def validate_dataset_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError("Dataset YAML must define a 'names' list or mapping.")
    names = data["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict):
        raise ValueError("'names' must be a list or integer-keyed mapping.")
    # Reuse the inference module's strict class-name validation.
    WeaponDetector._resolve_weapon_classes(names)
    data["names"] = {int(k): str(v) for k, v in names.items()}
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="YOLO dataset YAML with train/val and both class names")
    parser.add_argument("--base-model", default="yolov8n.pt", help="Ultralytics pretrained initialization")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="Use cpu or CUDA device index such as 0")
    parser.add_argument("--project", default="runs/weapon")
    parser.add_argument("--name", default="firearm_knife_yolov8")
    args = parser.parse_args()

    data_path = Path(args.data)
    validate_dataset_yaml(data_path)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install dependencies with: pip install -r requirements-weapon.txt") from exc

    model = YOLO(args.base_model)
    result = model.train(
        data=str(data_path), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device, project=args.project, name=args.name,
    )
    save_dir = Path(result.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        raise RuntimeError(f"Training finished but best checkpoint was not found: {best}")
    # Confirm that the resulting checkpoint exposes both required classes.
    WeaponDetector(best, model=YOLO(str(best)))
    print(f"Trained weapon checkpoint: {best}")
    print("Next: evaluate on a held-out, video-disjoint test set before deployment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
