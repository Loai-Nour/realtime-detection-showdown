# Pair 1 results: YOLOv5s with attention blocks on KITTI

**Setup (all models):** 30 epochs from `yolov5s.pt`, batch 16, image size 640, YOLOv5 default hyperparameters and seed, one run per model on a Kaggle Tesla T4. Evaluation on the KITTI **test split** (746 images, 4075 objects, 8 classes) with `val.py --task test` (conf 0.001, IoU 0.6, batch 32). Split built from the 7481 labelled KITTI images with seed 42 (5240 train / 1495 val / 746 test).

## Test-split metrics

| Model | P | R | mAP@50 | mAP@50-95 | Params | GFLOPs | Size (MB) | Inference (ms/img) | Inference FPS | Total (ms/img) |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv5s baseline | 0.829 | 0.815 | 0.866 | 0.589 | 7,031,701 | 15.8 | 14.3 | 4.1 | 244 | 5.4 |
| BaseECA | 0.819 | 0.791 | 0.853 | 0.585 | 5,850,520 | 14.9 | 12.0 | 3.9 | 256 | 5.3 |
| BaseECAx2 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| BaseSE-ECA | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

Notes: inference FPS = 1000 / inference time per image; total = pre-process + inference + NMS. Speed is one measurement at batch 32, so differences of a few tenths of a millisecond are noise. Size = file size of `runs/train/<name>/weights/best.pt` (14.3 MB = 13,997 KB and 12.0 MB = 11,672 KB as shown by Windows, converted to decimal MB).

## Per-class mAP@50 (test split)

| Class | Objects | Baseline | BaseECA |
|---|---|---|---|
| Car | 2924 | 0.959 | 0.958 |
| Van | 289 | 0.935 | 0.927 |
| Truck | 102 | 0.965 | 0.969 |
| Pedestrian | 451 | 0.782 | 0.767 |
| Person_sitting | 19 | 0.604 | 0.561 |
| Cyclist | 171 | 0.872 | 0.862 |
| Tram | 35 | 0.971 | 0.960 |
| Misc | 84 | 0.836 | 0.820 |

## Files

`results/pair1/` also holds `results.csv`, `results.png` and `confusion_matrix.png` of each training run, and the training and evaluation logs.
