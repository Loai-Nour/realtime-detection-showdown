# RT-DETRv4 Evaluation Metrics and Results

## 1. Overview

This document describes the evaluation metrics, experimental results, and inference benchmark recorded for the RT-DETRv4 project.

The team results are taken from the experiment records in `results/pair2/`.

Two datasets were evaluated:

- COCO 2017 validation dataset.
- KITTI dataset using a separate fine-tuned detector.

The inference benchmark was performed separately on an NVIDIA Tesla T4 GPU.

## 2. Evaluation Metrics

The project uses bounding-box evaluation through the COCO evaluation protocol.

### 2.1 Average Precision (AP)

AP measures object detection accuracy by evaluating predicted bounding boxes against ground-truth boxes at multiple Intersection over Union (IoU) thresholds.

The main COCO AP metric averages results across IoU thresholds from 0.50 to 0.95, using increments of 0.05.

Higher AP indicates better detection accuracy.

### 2.2 AP50

AP50 measures average precision at an IoU threshold of 0.50.

A predicted bounding box is considered a match when its IoU with the corresponding ground-truth box meets or exceeds 0.50.

### 2.3 AP75

AP75 measures average precision at an IoU threshold of 0.75.

It requires a more accurate overlap between predicted and ground-truth bounding boxes than AP50.

### 2.4 Average Recall (AR)

Average Recall measures how well the detector finds ground-truth objects.

The COCO evaluator reports recall at different maximum detection limits, including:

- AR@1: Maximum of one detection per image.
- AR@10: Maximum of ten detections per image.
- AR@100: Maximum of one hundred detections per image.

### 2.5 Frames Per Second (FPS)

FPS measures inference speed by counting how many images the detector processes per second.

Higher FPS indicates faster inference.

FPS depends on the hardware, input resolution, batch size, numerical precision, and measurement procedure.

### 2.6 Model Parameters

The parameter count represents the number of learnable values in the model.

It provides an indication of model complexity.

### 2.7 Model Size

Model size represents the recorded storage size of the model in megabytes (MB).

## 3. COCO 2017 Validation Results

The team evaluated the released RT-DETRv4 small-model checkpoint on the COCO 2017 validation dataset.

### Evaluation Setup

| Property | Value |
|---|---|
| Dataset | COCO 2017 validation |
| Number of images | 5,000 |
| Evaluated checkpoint | `small.pth` |
| Checkpoint source | EMA |
| Input resolution | 640 × 640 |
| Evaluation batch size | 2 |
| Evaluator | COCO bounding-box evaluator |

### Results

| Metric | Result |
|---|---:|
| AP | 49.82 |
| AP50 | 67.12 |
| AP75 | 53.98 |

The results are obtained from the recorded evaluation using the released pretrained checkpoint and the official evaluation pipeline.

**Important:** This experiment evaluates pretrained weights. It is not a new COCO training run performed by the team.

### Additional COCO Metrics

The evaluator also recorded the following results:

| Metric | Result |
|---|---:|
| AP Small | 30.60 |
| AP Medium | 53.43 |
| AP Large | 67.23 |
| AR@1 | 37.79 |
| AR@10 | 63.83 |
| AR@100 | 70.46 |
| AR Small | 51.09 |
| AR Medium | 75.28 |
| AR Large | 87.79 |

## 4. KITTI Evaluation Results

A separate experiment was performed using the KITTI dataset.

The detector was fine-tuned using an eight-class configuration.

### Dataset Split

| Split | Images | Annotations |
|---|---:|---:|
| Training | 5,240 | 28,307 |
| Validation | 1,495 | 8,185 |
| Testing | 746 | 4,075 |

### Evaluation Setup

| Property | Value |
|---|---|
| Dataset | KITTI |
| Number of classes | 8 |
| Evaluated split | Test |
| Evaluated images | 746 |
| Evaluator | COCO bounding-box evaluator |
| Configuration | `results/pair2/test.yml` |

### Results

| Metric | Result |
|---|---:|
| AP | 40.64 |
| AP50 | 61.33 |
| AP75 | 45.92 |

These results belong to the separate KITTI fine-tuning experiment.

They should not be interpreted as a direct comparison with the COCO results because the datasets, class configurations, and evaluated checkpoints differ.

## 5. Inference Benchmark

The repository records a separate inference benchmark measuring the deployed detector's forward-pass performance.

### Benchmark Setup

| Property | Value |
|---|---|
| GPU | NVIDIA Tesla T4 |
| Input resolution | 640 × 640 |
| Batch size | 1 |
| Precision | FP32 |
| Warm-up iterations | 30 |
| Timed iterations | 200 |
| Measurement | Deployed forward pass only |

### Benchmark Results

| Metric | Result |
|---|---:|
| FPS | 52.15 |
| Parameters | 10,229,429 |
| Recorded model size | 41.47 MB |

The benchmark measures the detector's forward pass after warm-up iterations.

The reported FPS is specific to the hardware and measurement configuration above.

### Benchmark Software Environment

| Property | Recorded Value |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| CUDA | 13.0 |

## 6. Evaluation Environment

The COCO evaluation environment is recorded separately in `results/pair2/environment.json`.

| Property | Recorded Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| Python | 3.11.9 |
| PyTorch | 2.7.1+cu118 |
| TorchVision | 0.22.1+cu118 |
| CUDA | 11.8 |

The COCO evaluation and the inference benchmark were conducted in different recorded environments.

Therefore, their hardware and software configurations should not be mixed when interpreting the results.

## 7. Reference Results from the RT-DETRv4 Paper

The original RT-DETRv4 implementation reports the following COCO results:

| Model | AP | FPS |
|---|---:|---:|
| RT-DETRv4-S | 49.8 | 273 |
| RT-DETRv4-M | 53.7 | 169 |
| RT-DETRv4-L | 55.4 | 124 |
| RT-DETRv4-X | 57.0 | 78 |

These are paper-reported results and are separate from the team's experiments.

The paper's FPS values should not be directly compared with the team's 52.15 FPS benchmark because the inference configurations and measurement environments differ.

Reference: https://github.com/RT-DETRs/RT-DETRv4

## 8. Summary

The recorded experiments demonstrate the following:

- The released small-model checkpoint achieved 49.82 AP on COCO 2017 validation.
- The separately fine-tuned KITTI detector achieved 40.64 AP on the held-out test split.
- The deployed detector achieved 52.15 FPS on an NVIDIA Tesla T4 using FP32 precision and batch size 1.
- The benchmark recorded 10,229,429 parameters and a model size of 41.47 MB.

All results should be interpreted according to their individual datasets, checkpoints, hardware, and evaluation configurations.

## 9. Reproducibility Files

The following repository files contain the original experiment records:

- `results/pair2/coco.json` — COCO evaluation metrics.
- `results/pair2/evaluation.txt` — COCO evaluation log.
- `results/pair2/test.json` — KITTI test metrics.
- `results/pair2/kitti-test.txt` — KITTI evaluation log and dataset split.
- `results/pair2/benchmark.json` — inference benchmark measurements.
- `results/pair2/environment.json` — COCO evaluation environment.
- `results/pair2/coco.yml` — COCO configuration.
- `results/pair2/test.yml` — KITTI configuration.
