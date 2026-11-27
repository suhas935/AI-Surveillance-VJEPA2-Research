# Reproducing the accepted paper: evidence checklist

## 1. Dataset and provenance
- [ ] Verify the source CCTV Action Recognition dataset identity, version, counts, download date and terms.
- [ ] Record source footage provenance; do not publish licensed/unknown-license clips.
- [ ] Recover the *exact* source-label -> eight-target-class mapping. Do not guess from class names.
- [ ] Recover the original train/val/test video lists and source-video grouping to prevent leakage.
- [ ] Confirm Kinetics subset selection and training-only use. Evaluate video overlap with the encoder's pretraining.
- [ ] Verify paper-reported counts (2,600 CCTV clips, 2,100 Kinetics training clips, 705 test clips) against original experiment artifacts.

## 2. V-JEPA 2 model and training
- [ ] Pin a compatible model/checkpoint revision and processor.
- [ ] Confirm 64-frame 256×256 input, token pooling and exact embedding shape.
- [ ] Check the MLP architecture and dropout against the original code.
- [ ] Recover trained MLP weights and class order, or retrain with logged seeds/hyperparameters.
- [ ] Log encoder, dataset, software and hardware hashes/versions.

## 3. Integrated inference
- [ ] YOLOv8n detector with documented preprocessing and model version.
- [ ] Real appearance-metric DeepSORT (not just Kalman + IoU).
- [ ] Clip inference at documented stride and fusion of trained classifier labels with geometric rules.
- [ ] Cooldown, persistence, evidence and user-review dashboard.

## 4. Evaluation
- [ ] Recompute confusion matrix; per-class support, precision, recall, F1, overall accuracy and macro-F1.
- [ ] Re-run baselines using identical video-level splits and seeds.
- [ ] Re-run 16/32/64-frame, encoder-tuning, data-source and temporal-input ablations.
- [ ] Compute mAP, MOTA, IDF1 and ID-switches using annotated footage.
- [ ] Record alert false positives per camera-hour and true-positive rates with documented ground truth.
- [ ] Measure module latency and end-to-end FPS on each named machine.
- [ ] Separate measured values from previously reported paper numbers.

**Policy:** Tests passing on synthetic samples do not establish paper-level research metrics.
