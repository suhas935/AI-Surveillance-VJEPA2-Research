# Team handover — AI Surveillance V-JEPA 2 Research

## Start here
This is the independent implementation of the accepted paper “AI-Based Intelligent Surveillance System Using V-JEPA 2 Temporal Behaviour Analysis”. Work only in https://github.com/suhas935/AI-Surveillance-VJEPA2-Research. Do not copy code from or modify the old demonstration repository. Ask the repository owner for collaborator access; never share passwords or tokens.

Current baseline: Phase 1 and Phase 2 code committed, GitHub Actions passed on adee7fa. Actual dataset, labels and source-video provenance are not verified. Training, inference and dashboard are not implemented. No paper metric has been reproduced.

## 1. Machine and environment
CPU-only machine: documentation, review, annotation, inventory, splitting and unit tests. GPU machine: video decoding, frozen encoder extraction, MLP training and benchmarking. Prefer Windows 10/11 or Linux, Python 3.10 or 3.11, Git, VS Code, 16 GB or more RAM (32 GB preferable), SSD with at least 100 GB free as a planning estimate; check actual dataset/cache size. NVIDIA CUDA GPU preferred; 8 GB VRAM is a starting point for batch-size-one experiments, not a guarantee; 16–24 GB offers more headroom. Paper measurement machine was i7 / RTX 4060 / 16 GB RAM; record the actual GPU and VRAM instead of assuming equivalence. If memory is insufficient, use a larger GPU or approved cloud notebook/VM with persistent private storage. Do not upload footage to cloud services without permission. The MLP is small and can run on CPU after embeddings are cached.

PowerShell:
```powershell
git clone https://github.com/suhas935/AI-Surveillance-VJEPA2-Research.git
cd AI-Surveillance-VJEPA2-Research
git remote -v
git switch main
git pull --ff-only origin main
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest -v
nvidia-smi
Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory
Get-PSDrive -PSProvider FileSystem
```
If activation is blocked, use .\.venv\Scripts\python.exe directly for each Python command. If nvidia-smi fails, check driver and hardware with the machine owner; it is not needed for Phase 2.

GPU dependencies are NOT installed by requirements-dev.txt. At Phase 3/4 select a compatible PyTorch CUDA wheel from https://pytorch.org/get-started/locally/ for the actual platform/driver; use the generated command in the activated environment. Verify:
```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```
Future dependencies: compatible torch/torchvision, transformers (or official V-JEPA 2 implementation), OpenCV, numpy, scikit-learn, ultralytics, an appearance-enabled DeepSORT implementation, Flask, database tooling. Pin and test exact versions when each phase is implemented; do not blindly install latest packages or claim an untested requirements lock works. Check model card at https://huggingface.co/facebook/vjepa2-vitl-fpc64-256 and pin checkpoint revision, processor and license. Save environment details with each experiment.

## 2. Dataset: runnable now
Read docs/PHASE2_DATASET.md and configs/experiment.yaml. Download authorized dataset from https://www.kaggle.com/datasets/jonathannield/cctv-action-recognition-dataset ; paper reports unknown license, 13 classes, 2600 clips, 200 each. Verify terms/version and keep footage private.
```powershell
New-Item -ItemType Directory -Force data/raw/cctv
# Extract the archive into data/raw/cctv before running:
python -m research.dataset_prepare --root data/raw/cctv --out results/phase2
Copy-Item results/phase2/review_template.csv results/phase2/reviewed.csv
```
Send actual inventory counts, missing classes and dataset version to the team. Recover original class mapping and source IDs from experiment records if possible. Otherwise agree on a new annotation rubric and record evidence and disagreements. Fill target_label, source_video_id and review_evidence for every reviewed row; preserve hashes. Do not infer falling from lying down, suspicious intent from appearance, or crowding/loitering from folder names. Verify decode, duration, overlapping/near duplicate footage, and class coverage before training. No fabricated source IDs. Then:
```powershell
python -m research.dataset_prepare --root data/raw/cctv --out results/phase2 --reviewed results/phase2/reviewed.csv --seed 42
python -m pytest -q
```
Outputs: manifest.csv, train.csv, val.csv, test.csv, summary.json. New 70/15/15 grouped protocol is not the original split. Freeze approved manifests, checksum and mapping before tuning. Keep Kinetics-400 (paper reports 2100 filtered clips) training-only, with documented provenance and class selection; integration is pending.

## 3. Implementation roadmap — not runnable commands yet
| Phase | Deliverable and acceptance gate |
|---|---|
| 3 | Decode videos, test invalid/short clips, document 64-frame sampling/padding, RGB and processor normalization, 256x256 input. Log failures; do not silently drop samples. |
| 4 | Frozen V-JEPA 2 encoder in eval/inference mode; verify actual token tensor and pooled 1024-d vector; cache per-clip embeddings keyed by video hash, preprocessing and checkpoint revision. Start batch size 1, measure peak VRAM, increase only if safe. Validate finite outputs, deterministic eval and matching manifest IDs. |
| 5 | Train 1024 -> 512 -> ReLU -> dropout -> 8 MLP with real cached features, cross entropy, AdamW, LR 1e-4, batch 64 (paper settings); recover dropout, epochs and five seeds or document new choices. Select checkpoint on validation macro-F1 only; preserve class order. |
| 6 | Evaluate held-out CCTV test only after model selection; confusion matrix, accuracy, macro-F1, class support, precision/recall/F1, mean/std across five seeds and video-level bootstrap intervals. No tuning on test. |
| 7 | COCO-pretrained YOLOv8n, pinned weights and preprocessing; measure mAP against annotated frames. |
| 8 | Real appearance-based DeepSORT; verify association, track IDs and occlusions; measure MOTA, IDF1 and ID switches. |
| 9 | Rule fusion using classifier probabilities and track/detection geometry, calibrated validation thresholds, 30s cooldown per paper; review rule ambiguity against paper and document decisions. No inferred intent or automatic enforcement. |
| 10 | Flask dashboard and SQLite/MySQL persistence, operator review, access controls and retention; test with authorized recorded footage before any live feed. |
| 11 | Baselines and ablations on identical splits, module latency, FPS, false alerts/camera-hour and alert precision/recall; record actual hardware and benchmark method. |
| 12 | Reproducibility package, environment locks, scripts, checksums, evidence and limitations; distinguish original reported metrics from new results. |

Target order: normal, fighting, running, loitering, crowding, weapon_display, falling, suspicious. Encoder remains frozen; detector/tracker branch independent of clip classifier. Weapon-display classifier is not a dedicated firearm detector. Do not implement dummy predictions.

## 4. Collaboration and evidence
Use a separate feature branch for each new implementation and open a PR against main; coordinate with owner before changing experimental protocol.
```powershell
git switch main
git pull --ff-only origin main
git switch -c phase3/video-preprocessing
# After implementing and testing:
python -m pytest -v
git status --short
git diff
# Stage specific reviewed code/config/test paths, not datasets or secrets.
git add research tests docs configs
git diff --cached --stat
git commit -m "Phase 3: implement video preprocessing"
git push -u origin phase3/video-preprocessing
```
Never commit raw footage, private annotations/provenance, model weights, embeddings, credentials or private results. Verify staged files before commit; use approved private team storage for large artifacts. Record commit SHA, dataset version/checksums, manifest hash, mapping/rubric, seeds, exact software and model revisions, hardware, runtime, hyperparameters, training curves, validation selection, checkpoint hashes and evaluation outputs. See docs/REPRODUCIBILITY_CHECKLIST.md. Use docs/TEAM_PROGRESS.md at each handoff. The CPU teammate can review code, tests, logs and paper consistency; GPU teammate runs experiments and returns evidence. Keep actual metrics blank until measured.

## 5. Continue with ChatGPT
In a fresh chat share only the new repository URL, current phase, latest commit, hardware/driver details, command output and unresolved issues. Ask for inspection first, real code and tests, then commit/PR only in this repository. Never request fabricated paper results. Next action: Phase 2 audit on real dataset and review the mapping/provenance, not training.
