# Review: Enhancing YOLOv5 for Autonomous Driving (Adam and Tapamo, 2025)

Reviewer: Loai Nour

## 1. Summary
The paper aims to build a lighter object detector for self-driving cars that can run on small hardware. The authors take YOLOv5s and add channel attention blocks (ECA and SE), mainly in place of the last C3 block of the backbone; some variants also add ECA blocks near the detection outputs. They train on KITTI, compare the variants with the YOLOv5s baseline and with other YOLO models, and also test on BDD-100K.

## 2. Contribution and novelty
I see the contribution as a small step. ECA, SE and YOLOv5 already existed. What the paper adds is the choice of where to put these blocks, and a comparison of the results. The comparison is useful, but it is not a new method.

## 3. Strengths
- The idea is simple: one block is swapped, so it is easy to understand and implement.
- The model really does get smaller. In our runs BaseECA had about 17% fewer parameters and 6% fewer GFLOPs than the baseline.
- Several variants are compared, not just one, so the effect of adding more attention can be seen.
- The authors also test on BDD-100K, a harder dataset, and report that performance drops in difficult conditions.

## 4. Weaknesses and limitations
- **The numbers contradict each other.** BaseECAx2's parameters appear as both 43.7 M and 4.37 M, and the baseline YOLOv5s is listed with 70 M parameters although it has about 7 M (we measured 7.03 M). The 9.1 MB model size is given to different models in different sections. The text also says BaseECA beats the baseline in mAP@50, but Table 3 shows 90.9% against 91.4%.
- **No code for the modified models.** YOLOv5 itself is public, but we did not find the authors' code for their variants, so we had to write the blocks and decide their placement from the text and figures.
- **One result did not match.** The paper reports 13.0 GFLOPs for BaseECAx2. We measured 14.9 and could not explain the difference, since ECA blocks add almost no computation.

## 5. Reproducibility
We built the three variants on the Ultralytics YOLOv5 code (v7.0 plus later updates) and trained them and the baseline for 30 epochs (the paper used 300) on our own KITTI split.

- **Matched:** the order of the four models on mAP@50 and mAP@50-95 was the same as in Table 3. BaseECA's GFLOPs (14.9) also matched.
- **Did not match:** our accuracy was about 5 to 7 points lower in mAP@50 and 10 to 14 points lower in mAP@50-95, and BaseECAx2's GFLOPs differed. The shorter training is a likely reason for the lower accuracy, but we did not test it.

| Model | mAP@50 (paper / ours) |
|---|---|
| YOLOv5s | 91.4 / 86.6 |
| BaseECA | 90.9 / 85.3 |
| BaseECAx2 | 90.0 / 84.2 |
| BaseSE-ECA | 89.9 / 82.5 |

## 6. Overall opinion
I would trust this model in a real car only as a helper, as one part of a system with other sensors, and not as the only thing that detects road users. It is good at detecting cars (about 96% mAP@50 in our test), but weaker on pedestrians: BaseECA reached 76.7% mAP@50 with a recall of 0.66, so many pedestrians were missed. It was also not tested on real embedded hardware.
