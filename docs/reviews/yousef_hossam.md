# Review: RF-DETR (Robinson et al., arXiv 2511.09554)

Reviewer: Yousef Hossam (120230229)

## 1. Problem and contribution
Real-time detectors are usually designed and tuned around COCO, so they may not work as well on other datasets. Also, one fixed model cannot suit every device, because each has its own speed limit.

RF-DETR answers this with a detection transformer that is trained once and can then be configured in many ways. The main contributions are this family of models (with a segmentation version), a study of which settings are worth searching over, and a more consistent way of measuring latency.

## 2. Method
The model builds on LW-DETR and uses a DINOv2 backbone with large-scale pre-training.

The key idea is weight-sharing neural architecture search (NAS). At each training step a random configuration is picked and updated, so many sub-networks learn while sharing the same weights. Five settings change: image resolution, patch size, number of windows in attention, number of decoder layers and number of queries. After training, the configurations are tested on validation data, and the best one for each latency budget is chosen, usually without more training.

The authors also avoid learning-rate schedules and heavy augmentation, so the recipe depends less on a particular dataset.

## 3. Experiments and results
The paper evaluates on COCO and on RF100-VL, a collection of 100 different datasets. On COCO, the Nano model gets 48.0 AP at 2.3 ms on a T4, compared with 42.7 AP for D-FINE Nano. The 2XL model reaches 60.1 AP.

We ran two experiments with Nano:

| Experiment | Result |
|---|---|
| Released checkpoint on COCO val2017 | 47.90 AP (paper: 48.0) |
| Fine-tuned 10 epochs on KITTI, 746 test images | 80.08 mAP@50, 52.37 mAP@50-95 |

On KITTI we measured 49.4 FPS on a T4. This used PyTorch and included preprocessing, so it cannot be compared with the paper's TensorRT latency.

## 4. Strengths
- One training run gives several accuracy and speed options, which is useful when the target device is not fixed.
- Testing on RF100-VL checks more than performance on COCO.
- The latency study is practical. It deals with GPU power throttling and asks for speed and accuracy to be measured on the same model file.
- The released Nano checkpoint was easy to run and gave almost the reported score.

## 5. Weaknesses and limitations
- Nano is not small in parameters: 30.5 M against 3.8 M for D-FINE Nano. Similar latency on a T4 does not mean it will fit or run as well on a weak edge device.
- The gain does not seem to come mainly from NAS. In the paper's ablation (Table 5), changing to DINOv2 adds about 2 AP, while adding weight-sharing NAS adds only 0.3 AP at that step.
- The advantage is less clear outside COCO. On RF100-VL, Nano without extra fine-tuning has slightly lower AP than D-FINE Nano (57.8 against 58.2), although its AP50 is higher.
- The search is expensive. The authors estimate about 10,000 GPU hours for the COCO search, far beyond a student project.
- Pre-training differs between compared models. The paper notes that D-FINE Nano was not pre-trained on Objects365, so the Nano comparison is not only about architecture.

## 6. Reproducibility
The COCO accuracy of the released Nano model was reproducible: we were 0.1 AP below the paper. Differences in library version or preprocessing are possible reasons, but we did not test them.

This does not reproduce the whole paper. We did not run the architecture search, the RF100-VL experiments or the TensorRT latency benchmark. Our KITTI experiment fine-tuned the fixed Nano model, so it shows how well that model transfers, not how well NAS adapts to KITTI. Validation accuracy was still rising at epoch 10, so the KITTI numbers are probably not the model's best.