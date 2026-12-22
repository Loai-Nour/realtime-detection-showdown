# Review: Enhancing YOLOv5 for Autonomous Driving: Efficient Attention-Based Object Detection on Edge Devices

**Reviewer:** Mohamed Ibrahem (120230230)
**Course:** CSE 429, Computer Vision and Pattern Recognition, E-JUST
**Paper:** Adam and Tapamo, Journal of Imaging 11(8):263, 2025
**Project:** Real Time Detection Showdown (Pair 1, with Loai Nour)

> DRAFT NOTE: edit every sentence into your own words, and replace each [FILL IN] with your own view before submitting. Delete this note.

## 1. Problem

Object detectors for autonomous driving must run on edge devices with limited memory, compute and energy, yet standard detectors are large. The paper asks whether small channel-attention modules can improve YOLOv5s accuracy while keeping it light enough for real-time edge use.

## 2. Main idea

The authors insert two lightweight channel-attention modules into YOLOv5s: Efficient Channel Attention (ECA) and Squeeze-and-Excitation (SE). They build several variants (BaseECA, BaseECAx2, BaseSE, BaseSE-ECA, and a vehicles-only BaseSE-ECA). In BaseECAx2, ECA appears in both the backbone and the detection head. In BaseSE-ECA, SE is in the backbone and ECA is in the head. In our implementation (read from the paper's figures), the head has one ECA block on each of the three detection outputs. They test on KITTI and BDD-100K and compare with the YOLOv5s baseline and newer small detectors (YOLOv11n, YOLOv12n).

## 3. Strengths

- The idea is simple and cheap. In our implementation each ECA block has only 3 parameters, so its cost is almost nothing.
- The paper compares several placements (backbone, head, both) instead of one, which makes the discussion of where attention helps more useful.
- It evaluates on a second, harder dataset (BDD-100K) and reports the drop honestly.
- Efficiency is reported with several measures: GFLOPs, parameters, model size and FPS.

## 4. Weaknesses and limits

- **The accuracy claims are stronger than the evidence.** On BDD-100K, Table 6 shows mAP@50 of 46.6 (BaseECAx2), 47.2 (BaseSE), 48.0 (BaseSE-ECA) and 47.0 (baseline). These are within about one point of each other, and BaseECAx2 is below the baseline. The class-wise claim that ECA helps small objects and SE helps large ones rests on differences of under one point in most classes of Table 5.
- **Possible reporting errors.** BaseECAx2 is given as both 43.7 M and 4.37 M parameters, and the baseline YOLOv5s as 70 M, which is not plausible for YOLOv5s. The metric is written "mAP@95" where mAP@50-95 is presumably meant.
- **No repeated runs or variance.** Gaps of a fraction of a point cannot be called significant without several seeds.
- **Missing detail.** The architecture figures do not fully explain the reported 13.0 GFLOPs for BaseECAx2 (see section 5).
- Several comparison rows (YOLOv11n, YOLOv12n) may use different training settings, so they may not be a like-for-like comparison. [FILL IN: only keep this if you checked the paper's setup.]

## 5. Reported results versus our reproduction

We implemented BaseECAx2 and BaseSE-ECA on YOLOv5s and trained both on KITTI (8 classes, our own split of 5240 / 1495 / 746 images). Settings: 30 epochs, batch 16, `yolov5s.pt` initialization, 640 px, one seed, Tesla T4. [FILL IN: the paper's epoch count, after checking it.]

| Metric (test split) | Paper BaseECAx2 | Ours BaseECAx2 | Paper BaseSE-ECA | Ours BaseSE-ECA |
|---|---|---|---|---|
| Precision | 89.1 | 80.9 | 91.3 | 81.9 |
| Recall | 86.0 | 79.6 | 83.9 | 77.4 |
| mAP@50 | 90.0 | 84.2 | not stated | 82.5 |
| mAP@50-95 | not stated | 53.8 | not stated | 54.1 |
| GFLOPs | 13.0 | 14.9 | 13.7 (vehicles variant) | 14.9 |

What we found:

- Our mAP@50 is about 6 points below the paper's. The most likely reasons are far fewer training epochs (our mAP curves were still rising at epoch 29), a different data split, and a single seed.
- The two variants are very close on our test split (mAP@50-95 of 53.8 versus 54.1), so we cannot say one is better. This matches the paper's own small gaps.
- The ranking of classes matches the paper: vehicles are highest, then Cyclist and Pedestrian, with Person_sitting the weakest. Person_sitting has only 19 test instances, so its numbers are unstable.
- We could not reproduce 13.0 GFLOPs. Our model measures 14.9, the same value the paper reports for BaseECA. ECA adds almost no FLOPs, so the paper's lower figure likely comes from a design detail that its figures do not show.
- The attention variants versus the baseline: [FILL IN once Loai's baseline and BaseECA results are in].

## 6. Opinion

The paper is a reasonable, practical engineering study, and ECA and SE are easy to add to YOLOv5. But after reproducing it, I think the benefit in accuracy is small and not clearly different from noise, while the efficiency claims are harder to verify. I would use the ECA/SE variants only when a very small parameter increase is acceptable and when I can re-measure speed on my own hardware. [FILL IN: your own view, for example about edge deployment versus the transformer detectors our teammates studied.]
