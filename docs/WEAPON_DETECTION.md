# Weapon detection (firearms and knives)

## Scope

This module performs **object detection** for visible firearms and knives. It does not infer intent, possession, threat, or illegal activity. A detection is a visual alert candidate and must be reviewed by an operator. Occlusion, distance, lighting, replicas, tools, and visually similar objects can cause false negatives or false positives.

The implementation uses an explicitly supplied Ultralytics YOLO checkpoint. It does not ship weights, download weights automatically, use COCO weights as a weapon detector, or generate placeholder predictions.

## Required trained checkpoint

Provide a custom .pt checkpoint whose class names include both:
- firearm class: one of firearm, gun, pistol, handgun, rifle, weapon
- knife class: one of knife, dagger, blade

The loader validates the checkpoint class names and fails clearly if either category is missing. The project currently does **not** contain a trained weapon checkpoint. Obtain or train one using a dataset with documented provenance, labels, license, and train/validation/test separation. Do not commit datasets or checkpoints unless redistribution is permitted.

## Install on Windows PowerShell

From the repository root:

~~~powershell
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-weapon.txt
~~~

PyTorch installation can be hardware-specific. Install the compatible CPU or CUDA build from the official PyTorch selector before installing/running Ultralytics if needed.

## Run on a video

~~~powershell
python -m research.weapon_detection --source "data/raw/test_video.mp4" --weights "checkpoints/weapon_detector.pt" --device cpu --confidence 0.35 --output "results/weapon_test.mp4"
~~~

Use --device 0 for a compatible CUDA GPU. The output video is annotated and console detections include frame index, class and confidence. The script fails rather than silently falling back if the checkpoint is missing or lacks either required class.

## Tests

The unit tests use a small fake model only to test parsing, class validation and output formatting. They do not claim model accuracy or verify real-world detection. A separate held-out video evaluation is required once a licensed, trained checkpoint and ground-truth annotations are available.

## Research reporting

Report per-class precision, recall, AP/mAP, confusion matrix, confidence threshold, image resolution, dataset source/license, split method, checkpoint hash, hardware, and inference FPS. Include difficult conditions (small objects, partial occlusion, low light) and false-positive examples. Never report test-set tuning as independent evaluation.

## Train a detector from your own licensed annotations

The CCTV action-recognition clips are action labels, not automatically bounding-box annotations. They cannot be assumed to be YOLO detection labels. Prepare a separate dataset in Ultralytics YOLO detection format with bounding-box labels for both firearm and knife objects, plus representative hard negatives (phones, tools, toys, etc.). Keep train/validation/test videos disjoint.

Example dataset YAML (paths must match your local dataset):

~~~yaml
path: data/weapon_detection
train: images/train
val: images/val
test: images/test
names:
  0: firearm
  1: knife
~~~

Train on a suitable machine:

~~~powershell
python -m research.train_weapon_detector --data "data/weapon_detection/data.yaml" --base-model yolov8n.pt --epochs 100 --imgsz 640 --batch 4 --device 0
~~~

For CPU-only training use --device cpu; it will be substantially slower. The script checks that the dataset class list includes both target categories and verifies the resulting best.pt checkpoint. It does not manufacture labels or create a dataset for you. Review Ultralytics licensing and the chosen base-weight license before redistribution.

After training, pass the resulting runs/weapon/firearm_knife_yolov8/weights/best.pt path to the inference command above. Evaluate only on the held-out test split and record the checkpoint hash and metrics.
