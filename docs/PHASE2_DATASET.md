# Phase 2: CCTV dataset preparation

Paper reference [40]: https://www.kaggle.com/datasets/jonathannield/cctv-action-recognition-dataset
The paper reports 13 classes, 200 clips each, 2600 total, MP4, 3–10 seconds, unknown license. The actual downloaded version and current terms remain unverified. Do not redistribute footage. Record download date, version, archive checksum and permissions locally.

## Mapping status
The paper states eight targets but does not enumerate the mapping. The following are hypotheses for annotation review, NOT recovered labels:
- fall -> falling; run -> running; walk/sit/stand -> normal candidates.
- hit/kick/struggle/grab -> fighting candidates only with contextual evidence.
- gun -> weapon_display candidate only if visible display is confirmed.
- lying down is not proof of falling; sneak and throw are not proof of suspicious intent.
- loitering and crowding have no explicit source folder; require clip-level evidence or additional documented annotations. Do not force a mapping to fill classes.
- suspicious needs a narrowly defined observable event rubric and human review, not identity, appearance or inferred intent.

Recover original annotation records if possible; otherwise document a new protocol, reviewer decisions and disagreements. The CSV requires a reviewed target, globally consistent original source-video identifier and review evidence for every clip. Do not use clip names as source IDs unless provenance establishes they are independent. Exact duplicate conflicts are rejected; near-duplicate/overlapping clips must be identified manually or with a separate audit. No automatic label inference.

## Windows PowerShell
From repository root, after installing requirements-dev.txt and extracting authorized footage under data/raw/cctv:
```powershell
python -m research.dataset_prepare --root data/raw/cctv --out results/phase2
Copy-Item results/phase2/review_template.csv results/phase2/reviewed.csv
# Complete reviewed.csv using verified annotations and provenance; preserve SHA-256.
python -m research.dataset_prepare --root data/raw/cctv --out results/phase2 --reviewed results/phase2/reviewed.csv --seed 42
python -m pytest -q
```
Audit resolves class names from ancestor folders, reports actual counts and missing classes. It does not decode videos; verify duration, readability and annotation quality before training. The split uses a deterministic greedy group-stratification objective with new 70/15/15 targets and seed 42, not recovered original settings. Actual ratios may differ. Missing coverage fails explicitly. CSV manifests and summary are local, not research results. Keep Kinetics training-only; integration is deferred. Never commit raw data or private provenance. Do not train until the mapping and split are reviewed. No metrics have been reproduced.
