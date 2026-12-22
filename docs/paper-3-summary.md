# Paper 3: RF-DETR (Pair 3)

**Paper:** RF-DETR: Neural Architecture Search for Real-Time Detection Transformers
**Authors:** Isaac Robinson, Peter Robicheaux, Matvei Popov (Roboflow), Deva Ramanan, Neehar Peri (Carnegie Mellon University)
**arXiv:** 2511.09554 | **Code:** https://github.com/roboflow/rf-detr

---

## 1. Summary

**Problem.** Real-time closed-vocabulary detectors such as D-FINE and RT-DETR are fast, but they lag behind large pre-trained models when they are moved to new, diverse datasets. A single fixed architecture also cannot suit every hardware budget, because each user needs a different trade-off between accuracy and latency.

**Method.** RF-DETR is a family of detection (and segmentation) transformers built with neural architecture search (NAS). A pre-trained base network is fine-tuned on the target dataset, and thousands of architecture variants are then evaluated from that one training run, without re-training each one, so the model can be matched to a target latency. The paper also revisits which "tunable knobs" the search should vary so that DETRs transfer better across domains. The models are scheduler-free and rely on large-scale pre-training, with a DINOv2 backbone. The result is six sizes: N, S, M, L, XL and 2XL.

**Datasets.** COCO (detection and segmentation) and RF100-VL, a benchmark made of 100 different datasets used to test transfer to varied domains.

**Key results.** RF-DETR Nano reaches 48.0 AP on COCO at about 2.3 ms latency, which the paper reports as 5.3 AP above D-FINE Nano. The 2XL model is reported as the first real-time detector above 60 AP on COCO. Latency is measured on an NVIDIA T4 with TensorRT, FP16 and batch size 1.

## 2. Part A: reproduction on COCO val2017

We ran the released pretrained **RF-DETR Nano** checkpoint on all 5000 COCO val2017 images and scored it with the official COCO evaluator (pycocotools). No training was done.

| Model | Paper AP | Our AP | Difference |
|---|---|---|---|
| RF-DETR Nano | 48.0 | 47.90 | -0.10 |

Our AP50 was 66.84. Setup: Kaggle, Tesla T4, rfdetr 1.13.2, 5000 images, detection threshold 0.001, at most 100 detections per image.

**Why the numbers differ (-0.10 AP).** The gap is far smaller than 1 AP, so we count this as a successful reproduction. Possible causes, which we did not isolate one by one: (1) our rfdetr version (1.13.2) may not be the one the authors used for the paper's number, and the project's own README lists a slightly different Nano AP (48.4) than the paper (48.0), which shows that the published figure depends on the exact release; (2) the `predict()` function handles resizing and preprocessing in its own way, which can differ slightly from the authors' evaluation script; (3) we ran in PyTorch on a Tesla T4, while the paper measures speed with TensorRT in FP16, and numeric precision can shift scores in the second decimal place. Training epochs are not a factor, because we used the released checkpoint.

---

## 3. Part B: fine-tuning on KITTI (details in results/pair3/metrics.md)

We fine-tuned the pretrained RF-DETR Nano on the KITTI train split (5240 images, 8 classes) for 10 epochs and evaluated the best checkpoint on the KITTI **test** split (746 images, never used for training or model selection).

| Metric | Value |
|---|---|
| mAP@50 (KITTI test, 746 images) | 80.08 |
| mAP@50-95 (KITTI test) | 52.37 |
| Params | 30.17 M |
| Model size (MB) | 121.0 (checkpoint_best_total.pth) |
| FPS (Tesla T4, batch size 1, PyTorch) | 49.4 |

Training setup: 10 epochs, batch size 4, gradient accumulation 4 (effective batch 16), lr 1e-4, Tesla T4, rfdetr 1.13.2, about 4.4 to 4.8 minutes per epoch. The validation mAP@50-95 rose from 0.317 after epoch 1 to 0.519 after epoch 10 and was still improving, so more epochs would likely help.
