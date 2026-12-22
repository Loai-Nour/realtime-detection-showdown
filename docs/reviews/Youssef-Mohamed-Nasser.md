# RT-DETRv4-S and the cost of real-time detection

**Youssef Mohamed Nasser (120230199) · Computer Vision · Pair 2**

## 1. Problem and contribution

A road camera delivering 30 frames per second gives a system about 33 milliseconds to process each frame before the next one arrives. A more accurate detector has limited value if it cannot keep up. Liao et al. investigate whether a small detector can learn from a much larger vision model while retaining its original inference cost. Their strongest evidence for the small model is the comparison with DEIM-S. Both detectors have roughly 10 million parameters and a reported latency of 3.66 milliseconds, yet RT-DETRv4-S raises COCO average precision from 49.0 to 49.8 [1, Table 1].

## 2. How the detector learns

The small model uses an HGNetv2 backbone to extract features at several resolutions. A hybrid encoder combines local detail with information from across the image. The decoder uses object queries to predict categories and bounding boxes.

During training, a frozen DINOv3 teacher processes the same image. The Deep Semantic Injector projects the detector’s high-level attention features into a form that can be compared with the teacher’s representation. A second mechanism, Gradient-guided Adaptive Modulation, adjusts the weight of that comparison as training progresses. Once training ends, the detector can process new frames without running the teacher [1, section 3].

## 3. Experiments and results

Pair 2 evaluated the released small checkpoint on all 5,000 COCO val2017 images. AP averages detection performance across overlap thresholds from 0.50 to 0.95. AP50 and AP75 use individual thresholds, with AP75 requiring tighter localization [1, 2].

| COCO val2017 | AP | AP50 | AP75 |
|---|---:|---:|---:|
| Published RT-DETRv4-S | 49.8 | 67.1 | 54.0 |
| Pair 2 evaluation | 49.822 | 67.121 | 53.976 |

In a separate transfer experiment, Pair 2 fine-tuned the detector on 5,240 KITTI images for five epochs. The fifth epoch achieved the highest AP on 1,495 validation images. On the 746 held-out images, the selected checkpoint scored 61.33 AP50 and 40.64 AP [3]. The two datasets differ in classes and scenes, so the difference between their AP scores cannot tell us how much fine-tuning helped.

## 4. Strengths

The released weights make it possible to check the accuracy claim on modest hardware. Pair 2 completed the full COCO evaluation on a laptop GPU with 4 GB of memory. Agreement at both overlap thresholds also gives more confidence in the predicted box locations than a single successful demonstration image would provide.

## 5. Limitations

The paper reports 273 FPS on a Tesla T4 using TensorRT FP16. Pair 2 measured 52.15 FPS on a T4 using PyTorch FP32 with the eight-class KITTI model [1, 4]. The execution engine, precision and model head all differ. This comparison cannot isolate the effect of any one change. The team also timed only the forward pass, leaving out image decoding, data transfer and postprocessing.

## 6. Reproducibility

All three COCO scores agree with the published results to one decimal place. The 0.022-point AP difference falls within the rounding interval. This supports the accuracy of the released checkpoint. Repeating the authors’ 120-epoch training procedure would be a separate test of how reliably the method produces those weights [1, 2].

## 7. Assessment

RT-DETRv4-S merits a trial in a 30 FPS road-camera prototype. At 52.15 FPS, the forward pass averaged about 19 milliseconds, leaving roughly 14 milliseconds for the rest of a sequential pipeline. That margin could disappear on busy frames. The deciding test would be to time complete frames in dense traffic and check how often the system exceeds 33 milliseconds. For a live camera, a high average can hide the delays that matter most.

## References

1. Liao et al. (2025). [RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models](https://arxiv.org/pdf/2510.25257). Revised paper, sections 3–4, Table 1 and implementation details.
2. Pair 2. COCO evaluation records, `results/pair2/coco.json` and `evaluation.txt`.
3. Pair 2. KITTI experiment, `results/pair2/training.txt` and `test.json`.
4. Pair 2. T4 timing protocol and measurements, `results/pair2/benchmark.json`.

[Pair 2 experiment records](https://github.com/Loai-Nour/realtime-detection-showdown/tree/main/results/pair2)
