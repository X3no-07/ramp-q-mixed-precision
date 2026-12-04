# RAMP-Q supplementary experiments, December 4, 2026

These are sanitized, aggregate research materials. This archive includes the exercised scripts and protocols. RUOD scripts require the project's original local training/evaluation harness, split, calibrations, and frozen checkpoints/caches; their presence does not make these private inputs public or supply an end-to-end runnable RUOD package. The metrics figures can be recreated directly from the aggregate metrics without the private inputs. COCO scripts use the official dataset and public pretrained detector weights obtained separately, with a required train-side coverage gate in the protocol. No image, checkpoint, prediction rows, or target identifiers are included.

- [Strict comparison protocol](matched/PROTOCOL.md) and [same-target fallback](matched/same_target_anchor/PROTOCOL.md).
- [AP/AR and false-positive budget results](metrics/METRICS_2026_12_04.md).
- [Non-small target protection protocol](protection/PROTOCOL.md).
- [COCO data and feasibility protocol](coco/COCO_PROTOCOL.md) and [train-only coverage outcome](coco/yolov8n_screen.json).

## Results at a glance

| Experiment | Outcome |
| --- | --- |
| 1. Matched control for G1-based pair selection | The strict matched control covered 10 and 10 distinct training images for YOLOv8n and YOLO11n, respectively; the same-target fallback covered 11 and 10. Both were below the frozen 25-image gate for each model. No matched-control model was trained, so the value of G1 validation over an otherwise matched selection rule remains unresolved. |
| 2. Standard metrics and operating points | On the 1,850-image internal holdout, diagnostic ranking improved small-target hits over generic hard-example ranking at every one of the 18 model/seed/false-positive-budget comparisons (2, 4, and 6 false positives per image). Standard detection AP did not consistently improve. Tuning thresholds on the holdout to compare equal false-positive counts is distinct from transferring thresholds fixed on 200 separate images. |
| 3. Non-small target protection | Twelve new simulated-INT8 training runs completed, with four arms evaluated per model and seed using two archived control arms. At 7,398 false positives, adding the penalty to diagnostic training never improved non-small hits without also reducing small hits across the six paired comparisons. Neither model met the predeclared joint gate. This is an exploratory test using the original bank because Experiment 1 did not qualify; it is not evidence isolating G1 selection. |
| 4. Public COCO replication | The frozen YOLOv8n training-side feasibility screen found 10 of the required 25 distinct images. The protocol stopped before follow-up training and before using the validation set. There is no external performance estimate. |

## Protection results by seed

Entries are net differences in matched detections on the internal holdout at exactly 7,398 false positives (1,850 images). These are counts, not percentage points. The second comparison checks whether the protected diagnostic model still beats ordinary QAT.

| Model | Seed | Protection vs diagnostic: small | Non-small | All | Protected diagnostic vs ordinary: small | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 711 | -5 | +46 | +41 | -1 | +36 |
| YOLOv8n | 712 | +7 | -27 | -20 | -10 | +13 |
| YOLOv8n | 713 | +12 | -8 | +4 | +40 | +74 |
| YOLO11n | 711 | -24 | -10 | -34 | +41 | 0 |
| YOLO11n | 712 | -11 | +6 | -5 | +50 | +28 |
| YOLO11n | 713 | +4 | -13 | -9 | +40 | -29 |

Full aggregate results: [YOLOv8n](protection/yolov8n_results.json) and [YOLO11n](protection/yolo11n_results.json), including gained/lost counts and all four arms. The penalty did not remove the small-versus-non-small trade-off consistently. This supplement reports simulated quantization, not deployment speed or board accuracy.
