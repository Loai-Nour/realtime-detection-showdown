# Pair 1 results: YOLOv5s with attention blocks on KITTI

**Setup (all four models):** 30 epochs from `yolov5s.pt`, batch 16, image size 640, YOLOv5 default hyperparameters and seed, one run per model on a Kaggle Tesla T4. Evaluation on the KITTI **test split** (746 images, 4075 objects, 8 classes) with `val.py --task test` (conf 0.001, IoU 0.6, batch 32). Split built from the 7481 labelled KITTI images with seed 42 (5240 train / 1495 val / 746 test).

## Test-split metrics

| Model | P | R | mAP@50 | mAP@50-95 | Params | GFLOPs | Size (MB) | Inference (ms/img) | Inference FPS | Total (ms/img) |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv5s baseline | 0.829 | 0.815 | 0.866 | 0.589 | 7,031,701 | 15.8 | 14.3 | 4.1 | 244 | 5.4 |
| BaseECA | 0.819 | 0.791 | 0.853 | 0.585 | 5,850,520 | 14.9 | 12.0 | 3.9 | 256 | 5.3 |
| BaseECAx2 | 0.809 | 0.796 | 0.842 | 0.538 | 5,850,529 | 14.9 | 12.0 | 4.2 | 238 | 5.5 |
| BaseSE-ECA | 0.819 | 0.774 | 0.825 | 0.541 | 5,883,294 | 14.9 | 12.0 | 4.3 | 233 | 5.7 |

Notes: inference FPS = 1000 / inference time per image; total = pre-process + inference + NMS. Speed is one measurement at batch 32, so differences of a few tenths of a millisecond are noise. Size = file size of `runs/train/<name>/weights/best.pt` in decimal MB (baseline 13,997 KB and BaseECA 11,672 KB as shown by Windows; BaseECAx2 11,955,633 bytes and BaseSE-ECA 12,021,996 bytes from the evaluation logs).

## Per-class mAP@50 (test split)

| Class | Objects | Baseline | BaseECA | BaseECAx2 | BaseSE-ECA |
|---|---|---|---|---|---|
| Car | 2924 | 0.959 | 0.958 | 0.954 | 0.953 |
| Van | 289 | 0.935 | 0.927 | 0.911 | 0.913 |
| Truck | 102 | 0.965 | 0.969 | 0.948 | 0.964 |
| Pedestrian | 451 | 0.782 | 0.767 | 0.766 | 0.771 |
| Person_sitting | 19 | 0.604 | 0.561 | 0.581 | 0.460 |
| Cyclist | 171 | 0.872 | 0.862 | 0.826 | 0.821 |
| Tram | 35 | 0.971 | 0.960 | 0.926 | 0.932 |
| Misc | 84 | 0.836 | 0.820 | 0.824 | 0.788 |

## Files

`results/pair1/` also holds `results.csv`, `results.png` and `confusion_matrix.png` of each training run, and the training and evaluation logs.
