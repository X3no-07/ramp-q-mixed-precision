# RUOD-R follow-up source snapshot

This snapshot accompanies the [bilingual progress report](../../docs/PROGRESS_2026_12_02.md) and [aggregate results](../../results/ruod_followup_20261202.json).

- `scripts/run_g1_pair_development.py` and `scripts/run_g1_pair_followup.py` run the fixed YOLO11n interventions. `score_g1_pair_followup.py`, `transfer_g1_pair_thresholds.py`, and `compare_yolo11_transferred_misses.py` evaluate stored detections at the specified operating points.
- `scripts/prepare_yolov8_ruod.py` and `scripts/train_yolov8_ruod.py` prepare the RUOD-R splits and train the YOLOv8n checkpoint. `run_yolov8_ruod_quant.py` and `score_yolov8_ruod_quant.py` generate and evaluate the simulated W8A8 intervention arms.
- `scripts/prepare_yolov8_single_pass.py`, `fit_yolov8_single_pass.py`, and `evaluate_yolov8_single_pass.py` generate the fresh INT8 candidate cache, freeze the three scoring models on development images, and measure their results on the fresh split. A raw score arm is included in evaluation.

Set `RAMPQ_GATE0_STAGE` to the local stage directory containing the prescribed frozen artifacts and `RAMPQ_RUOD_OUTPUT` to the output directory containing the prior `evaluation` cache. Split preparation reads the YOLO-format dataset under `RAMPQ_RUOD_DATA`. Fresh-image selection also reads the prior evaluation manifest in `RAMPQ_ORIN_STAGE`. The source and exported digests are in the [export manifest](../../export/SOURCE_FILES.jsonl).

The runs use externally held datasets, checkpoints, calibration caches and path-bearing split contracts. Those inputs, the per-image detections and the model weights are held outside this repository. The code validates required paths, checkpoint and plan digests, and cache completeness. This snapshot supports code inspection and aggregate result review, with full reruns requiring the archived inputs and corresponding environments. The YOLOv8n runs used Ultralytics 8.4.146 with CUDA PyTorch, torchvision NMS, OpenCV and, for AP, pycocotools.
