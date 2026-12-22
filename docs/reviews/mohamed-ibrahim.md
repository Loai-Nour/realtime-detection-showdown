# Review: Enhancing YOLOv5 for Autonomous Driving: Efficient Attention-Based Object Detection on Edge Devices

**Reviewer:** Mohamed Ibrahem (120230230)
**Course:** CSE 429, Computer Vision and Pattern Recognition, E-JUST
**Paper:** Adam and Tapamo, Journal of Imaging 11(8):263, 2025
**Project:** Real Time Detection Showdown (Pair 1, with Loai Nour)

## 1. Problem

Object detectors for autonomous driving must run on devices with limited memory, compute and energy. The paper asks whether channel-attention modules can make YOLOv5s lighter and faster while keeping its accuracy.

## 2. Main idea

The authors add Efficient Channel Attention (ECA) or Squeeze-and-Excitation (SE) to YOLOv5s, mainly in place of the last C3 block of the backbone. BaseECA changes only the backbone. BaseECAx2 also adds ECA to the detection head. BaseSE-ECA uses SE in the backbone and ECA in the head. The paper also reports BaseSE and a vehicles-only BaseSE-ECA. Models are tested on KITTI, several of them also on BDD-100K, and compared with YOLOv5s, YOLOv11n and YOLOv12n.

## 3. Strengths

- The idea is simple and easy to reproduce in part: one expensive block is swapped for a very small one. In our implementation an ECA block has only 3 parameters.
- Several placements are compared (backbone only, and backbone with head).
- A second, harder dataset (BDD-100K) is used, and the drop in accuracy is reported.
- Efficiency is measured in several ways: GFLOPs, parameters, model size and FPS.

## 4. Weaknesses and limits

- **The text and the tables disagree.** The text says BaseECA surpasses the baseline in mAP@50 and mAP@95, but Table 3 gives 90.9 and 68.9 for BaseECA against 91.4 and 69.5 for the baseline.
- **Accuracy gains are not shown.** On KITTI all three variants are below the baseline in mAP@50. On BDD-100K (Table 6) the mAP@50 values lie between 46.6 and 48.0, with the baseline at 47.0.
- **Reporting errors.** BaseECAx2 is listed with both 43.7 M and 4.37 M parameters, and the baseline with 70 M, while we measure 7.03 M.
- **No repeated runs.** Differences of about one point cannot be separated from noise without several seeds.
- **Missing detail.** The paper does not explain how BaseECAx2 reaches 13.0 GFLOPs, and it does not describe the training settings for YOLOv11n and YOLOv12n.
- **Edge deployment is not tested.** Training used a laptop GPU (Quadro P600), and no embedded device result is given.

## 5. Reported results and our reproduction

I trained BaseECAx2 and BaseSE-ECA on KITTI (8 classes; 5,240 training, 1,495 validation and 746 test images). We used 30 epochs, batch 16, `yolov5s.pt` initialization, 640 px, one seed and a Tesla T4. The paper used 300 epochs and batch 8. Our figures below come from YOLOv5 `val.py`.

| Metric | Paper BaseECAx2 | Ours BaseECAx2 | Paper BaseSE-ECA | Ours BaseSE-ECA |
|---|---|---|---|---|
| Precision | 89.1 | 80.9 | 91.3 | 81.9 |
| Recall | 86.0 | 79.6 | 83.9 | 77.4 |
| mAP@50 | 90.0 | 84.2 | 89.9 | 82.5 |
| mAP@50-95 | 65.9 | 53.8 | 67.6 | 54.1 |
| GFLOPs | 13.0 | 14.9 | 13.7 | 14.9 |
| Parameters (M) | 4.37 | 5.85 | 5.24 | 5.88 |

- **Accuracy is lower.** Our mAP@50 is 5.8 points (BaseECAx2) and 7.4 points (BaseSE-ECA) below the paper. Short training is the most likely reason, since the curves were still rising at the last epoch. We did not test this.
- **The order matches.** In both studies the order on mAP@50 is baseline (ours 86.6), BaseECA (85.3), BaseECAx2 (84.2), BaseSE-ECA (82.5).
- **The two variants are close.** On mAP@50-95 they differ by 0.3. Most of the mAP@50 gap comes from Person_sitting, which has only 19 test objects. In our common pycocotools benchmark they are nearly tied (mAP@50 of 83.2 and 83.1).
- **The savings are smaller than reported.** We could not reproduce 13.0 or 13.7 GFLOPs, or the lower parameter counts.
- **A caveat about our setup.** The inserted blocks shift the head layers, so some pretrained weights could not be loaded. This may disadvantage both variants, but we ran no control experiment.
- **Classes behave similarly.** Vehicle classes are easiest and Person_sitting is hardest, as in the paper.

## 6. Opinion

The paper is a practical engineering study with a modest contribution: ECA, SE and YOLOv5 already existed, and the new part is where they are placed. Its useful result is that replacing one C3 block with ECA shrinks the model at a small cost in accuracy. Our BaseECA had 17% fewer parameters for 1.3 points less mAP@50. I am not convinced that adding more attention blocks helps, because both head variants did worse in our runs and in the paper's own KITTI table. For a real edge system I would choose BaseECA over the two variants I trained, and I would measure its speed on the target device before claiming it is faster.