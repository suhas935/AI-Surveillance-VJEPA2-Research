# AI Surveillance — V-JEPA 2 Research

Research-focused implementation for the accepted paper **“AI-Based Intelligent Surveillance System Using V-JEPA 2 Temporal Behaviour Analysis.”**

> **Reproducibility status: INITIAL SCAFFOLD.** This repository does not yet reproduce the reported accuracy, F1, tracking metrics, or integrated performance. Model training, trained weights, the source dataset split, and benchmark artifacts must be provided or regenerated and verified. Do not represent scaffold code as trained behaviour recognition.

## Team onboarding — start here

- [Team handover and GPU setup](docs/TEAM_HANDOVER.md)
- [Phase 2 dataset preparation](docs/PHASE2_DATASET.md)
- [Team progress and handoff template](docs/TEAM_PROGRESS.md)

Phase 2 code is implemented; actual dataset verification and reviewed mapping/provenance are still required. GPU training is not yet implemented.

## Planned paper-aligned architecture

- **Frame branch:** COCO-pretrained YOLOv8 for people/vehicles + a separate custom-trained YOLO weapon detector for firearms/knives -> DeepSORT with *appearance* association -> geometry-based rules.
- **Clip branch:** 64 frames at 256×256 -> frozen `facebook/vjepa2-vitl-fpc64-256` -> mean-pooled 1024-d embeddings -> trained MLP (1024 -> 512 -> 8).
- **Fusion:** classifier labels and calibrated probabilities + detector/tracker geometries -> cooldown alerts -> event database -> operator dashboard.
- **Evaluation:** video-disjoint train/validation/test manifests; class-level precision/recall/F1; accuracy; mAP; MOTA/IDF1; alert precision/recall and false alerts/hour; FPS; ablations.

The research paper describes eight target classes: `normal`, `fighting`, `running`, `loitering`, `crowding`, `weapon_display`, `falling`, and `suspicious`.

## Phase 1 — dataset inventory (implemented)

The paper reports a source **CCTV Action Recognition Dataset** with 13 released classes: fall, grab, gun, hit, kick, lying down, run, sit, stand, sneak, struggle, throw, walk. It also reports Kinetics-400 training clips.

The precise eight-class mapping and original video-disjoint train/validation/test split must be recovered from original experiment artifacts or carefully documented; **we must not invent these to fit the reported metrics**.

```powershell
git clone https://github.com/suhas935/AI-Surveillance-VJEPA2-Research.git
cd AI-Surveillance-VJEPA2-Research
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
# After placing licensed source clips under data/raw/cctv:
python -m research.dataset_inventory --root data/raw/cctv --output results/cctv_inventory.csv
```

The inventory scans video files, records relative paths, approximate parent-folder source labels and file size. It does **not** assert that file names identify correct class labels or that source videos are independent; confirm labels and provenance before creating splits. It does not copy or redistribute any videos.

## Weapon detection (added)

A separate detection-only module is available for visible firearms and knives: see [weapon detection setup](docs/WEAPON_DETECTION.md). It requires an explicitly supplied custom YOLO checkpoint containing both classes. Standard COCO YOLO weights are not treated as a weapon detector. No trained weapon checkpoint is included yet, so real detections remain unavailable until a licensed dataset is prepared, a model is trained/evaluated, and the checkpoint is supplied. The unit tests validate interface behaviour only; they are not model-accuracy tests.

## Reproducibility and data handling

- Do not commit datasets, source footage, model checkpoints, credentials, or generated embeddings.
- The paper identifies the Kaggle CCTV dataset license as **unknown**. Review the dataset's current terms and original sources before public redistribution or commercial use.
- Store an immutable inventory with hashes/checksums in your research environment and track experiment parameters, split grouping, label mapping, seeds, and hardware.
- A public repository can contain research code without providing unauthorized copies of datasets or weights.
- Review `configs/experiment.yaml` and `docs/REPRODUCIBILITY_CHECKLIST.md` before training.

## Implementation status

| Component | Status |
|---|---|
| Paper-specific configuration | Initial metadata only |
| Dataset inventory | Implemented; local execution required |
| Split generation and label mapping | Implemented for reviewed inputs; original protocol and real data verification pending |
| Frozen V-JEPA 2 feature extraction | Not implemented |
| Trained eight-class MLP | Not implemented |
| Real DeepSORT appearance tracking | Not implemented |
| YOLOv8 + rule fusion | Not implemented |
| Dashboard and alert persistence | Not implemented |
| Weapon detector inference module | Implemented; requires trained checkpoint and real-video evaluation |
| Reproduced experimental results | Not verified |

This repository is independent of the separate working surveillance demonstration repository.
