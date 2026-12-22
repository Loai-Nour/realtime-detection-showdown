# RT-DETRv4 and the choice of where to teach a detector

**Amr Adel (120230206) · Computer Vision · Pair 2**

## 1. Problem and contribution

Recognizing a partly hidden cyclist and drawing a tight box around that cyclist are related tasks, but they need different kinds of information. The scene may help identify the rider, while small details such as the edge of a wheel help locate the object. This distinction raises a question for knowledge distillation. If a large vision model is good at recognizing what an image contains, should a smaller detector imitate it at every stage?

Liao et al. study where to introduce guidance from a teacher and how to control its influence during learning. Their experiments suggest that one carefully chosen point in the network can be more useful than several [1, Table 3].

## 2. Method

The teacher is a pretrained DINOv3 model whose weights stay fixed. The student continues to learn from annotated classes and boxes. It also learns from the teacher’s internal representation of each training image.

The Deep Semantic Injector (DSI) takes features from F5, the output of the hybrid encoder’s attention module. At this point, each location has already received context from other parts of the image. A learned projection makes the student features comparable with the teacher features. The alignment loss uses cosine similarity, so feature vectors can agree in direction even when their magnitudes differ [1, section 3].

The authors also address a practical difficulty. A loss value alone does not tell us how strongly it changes the network. Gradient-guided Adaptive Modulation (GAM) tracks the attention module’s share of the gradient magnitude over an epoch. It then adjusts the weight given to feature alignment in the next epoch.

## 3. Experiments and results

The paper’s ablation experiments separate the effects of individual design choices. Table 2 reports the following COCO validation results for a DEIM-L baseline [1].

| Training configuration | AP | AP50 | AP75 |
|---|---:|---:|---:|
| Baseline | 53.8 | 71.4 | 58.5 |
| DSI alone | 53.9 | 71.3 | 58.8 |
| DSI with GAM | 54.3 | 71.8 | 59.0 |

DSI alone improved overall AP by 0.1 point while AP50 fell slightly. Adding GAM raised AP another 0.4 points and improved both individual thresholds. In this experiment, controlling the strength of supervision accounted for most of the observed gain.

## 4. Strengths

The location experiment offers a particularly useful comparison. Aligning three backbone levels together gave 53.7 AP. Adding F5 to those three produced 53.8, while using F5 alone reached 54.3 [1, Table 3]. The four-location experiment already includes F5. Its lower result suggests that additional constraints can reduce the benefit of an otherwise useful signal.

## 5. Weaknesses and limitations

Tables 2 and 3 do not show how much the scores vary across random seeds. A difference of 0.1 point is difficult to interpret without that information. There is also a cost to generating teacher features during training. A team deciding whether to train from scratch would benefit from knowing the additional GPU hours and peak memory needed for each improvement.

## 6. Reproducibility

Pair 2 obtained 49.822 AP on COCO val2017 using the released small model, matching the revised paper’s 49.8 after rounding [1, 2]. That result checks the final detector. The DEIM-L comparisons above require separate training runs. The team’s KITTI experiment used a different dataset and disabled teacher supervision, so it cannot establish how much GAM contributed [3].

## 7. Assessment

The most persuasive finding is the advantage of targeting F5 alone. The explanation for that advantage remains open. Sharing a fixed loss weight across several layers might weaken supervision at F5, even if the other layers provide useful information. A revealing follow-up would keep the F5 weight constant, gradually add guidance at earlier layers and repeat each setting with several seeds. That would help distinguish competing training signals from a simple change in how the loss is distributed.

## References

1. Liao et al. (2025). [RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models](https://arxiv.org/pdf/2510.25257). Revised paper, section 3 and Tables 1–3.
2. Pair 2. COCO evaluation records, `results/pair2/coco.json` and `evaluation.txt`.
3. Pair 2. KITTI training configuration, `results/pair2/train.yml`, and test results, `results/pair2/test.json`.

[Pair 2 experiment records](https://github.com/Loai-Nour/realtime-detection-showdown/tree/main/results/pair2)
