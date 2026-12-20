# Paper 1: Enhancing YOLOv5 for Autonomous Driving with Efficient Attention

**Paper:** M. A. A. Adam and J. R. Tapamo, "Enhancing YOLOv5 for Autonomous Driving: Efficient Attention-Based Object Detection on Edge Devices", *Journal of Imaging* 2025, 11(8), 263. DOI: 10.3390/jimaging11080263. https://www.mdpi.com/2313-433X/11/8/263

**Pair 1:** Loai, Mohamed Ibrahem
**Code base:** Ultralytics YOLOv5 (v7.0), with our own ECA and SE modules added. The authors did not release code that we could find, so the modified models are our own implementation from the paper's description.

---

## 1. Problem

Self-driving cars need an object detector that is accurate and fast, and that runs on small, cheap hardware inside the vehicle (edge devices). YOLOv5s is a popular fast detector, but it is still heavy for very limited hardware. The paper asks: can we make YOLOv5s lighter and faster, without losing accuracy, by adding lightweight channel attention?

## 2. Method

Channel attention makes the network learn which feature channels matter and boost them, while turning down the useless ones. The paper uses two such blocks:

- **SE (Squeeze-and-Excitation):** averages each channel over the image, passes the result through two fully connected layers, and uses a sigmoid to produce one weight per channel.
- **ECA (Efficient Channel Attention):** does the same averaging, but replaces the fully connected layers with one small 1D convolution across neighbouring channels. It has only a handful of parameters, so it is cheaper than SE.

The key idea is to put these blocks in place of a C3 block (the expensive CSP block of YOLOv5) at selected positions. Three variants are built on YOLOv5s:

| Model | Change to YOLOv5s |
|---|---|
| BaseECA | The last C3 of the backbone (just before SPPF) is replaced by an ECA block. |
| BaseECAx2 | As BaseECA, plus ECA attention in the detection head. |
| BaseSE-ECA | The last backbone C3 is replaced by SE, with ECA in the head. |

Figures 3 and 4 of the paper show the placement. The backbone block (ECA or SE) replaces the last C3 right before SPPF. In BaseECAx2 and BaseSE-ECA, one ECA block also sits on each of the three detection outputs (small, medium and large objects), between the last C3 of that branch and the final 1x1 convolution (Conv2D) of the detector. In the figures these ECA blocks appear on the side branch towards the output, while the neck's downsampling path continues from the C3 block itself. Our YAML files in `src/pair1/` follow this reading.

## 3. Experimental setup in the paper

- **Data:** KITTI 2D object detection, 8 classes (car, van, truck, pedestrian, person sitting, cyclist, tram, misc), split 5220 train / 1495 val / 746 test images, images resized to 640 x 640. BDD-100K is used as an extra, harder test (night, motion blur, occlusion).
- **Training:** 300 epochs, batch size 8, default YOLOv5 hyperparameters (SGD, learning rate 0.01, momentum 0.937, weight decay 0.0005, one-cycle schedule, mosaic augmentation), on an NVIDIA Quadro P600 (4 GB).
- **Metrics:** precision, recall, mAP@50, mAP@50-95, GFLOPs, parameters, model size, FPS.

## 4. Main results reported by the authors

- All three variants cut computation compared with YOLOv5s (15.8 GFLOPs): BaseECA reaches 14.9 GFLOPs and BaseECAx2 reaches 13.0, the lowest.
- BaseECA reaches 90.9% mAP@50 on KITTI; BaseECAx2 reaches 90.0% with 40 FPS. In the paper's Table 3 the plain YOLOv5s baseline is slightly higher in accuracy (91.4% mAP@50), so the benefit of the attention variants is mainly lower computation, not higher accuracy.
- BaseSE-ECA trained on the vehicle classes only gives the best accuracy: 96.7% precision, 96.2% recall and 98.4% mAP@50.
- On BDD-100K all models lose accuracy, especially for small or fast objects such as motorcycles and riders. The authors attribute this to channel attention not modelling spatial or temporal changes.

## 5. Our reproduction setup (differences from the paper)

| | Paper | Ours |
|---|---|---|
| Epochs | 300 | 30 |
| Initial weights | not stated (default YOLOv5 settings) | pretrained `yolov5s.pt` (head re-initialised for 8 classes) |
| Batch size | 8 | 16 |
| Split (train / val / test) | 5220 / 1495 / 746 | 5240 / 1495 / 746 (seed 42, built from the 7481 labelled KITTI images) |
| GPU | Quadro P600 (4 GB) | Tesla T4 (Kaggle) |
| Software | PyTorch 2.0.1 | PyTorch 2.11, YOLOv5 v7.0 |

We used the same settings for all four models so that they can be compared with each other. Because of the much shorter training, we expect lower absolute accuracy than the paper.

## 6. Results: paper vs ours (KITTI)

TODO: fill the "ours" columns from `results/pair1/metrics.md` (test split). Paper values are from Table 3 (mAP) and the text (GFLOPs).

| Model | mAP@50 paper | mAP@50 ours | mAP@50-95 paper | mAP@50-95 ours | GFLOPs paper | GFLOPs ours | Params ours | Size (MB) ours | FPS ours (T4) |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv5s baseline | 91.4 | 86.6 | 69.5 | 58.9 | 15.8 | 15.8 | 7.03 M | 14.3 | 244 |
| BaseECA | 90.9 | 85.3 | 68.9 | 58.5 | 14.9 | 14.9 | 5.85 M | 12.0 | 256 |
| BaseECAx2 | 90.0 | TODO | 65.9 | TODO | 13.0 | TODO | TODO | TODO | TODO |
| BaseSE-ECA | 89.9 | TODO | 67.6 | TODO | TODO | TODO | TODO | TODO | TODO |

(The paper writes "mAP@95" for mAP@50-95. Our numbers are on the KITTI test split (746 images, 4075 objects), best checkpoint of one 30-epoch run per model. GFLOPs and parameters are from the fused model summary at 8 classes. FPS is inference only, from 1000 / the measured inference time per image (4.1 ms baseline, 3.9 ms BaseECA) at batch size 32 on a Tesla T4; it is a single measurement and not comparable with the paper's FPS, which was measured on different hardware. Model size is the file size of `best.pt` (the paper reports 12.1 MB for BaseECA; we measure 12.0 MB).)

## 7. Discussion

**Draft for baseline vs BaseECA** (BaseECAx2 and BaseSE-ECA to be added when Mohamed's runs are in):

- **Ranking.** The baseline scored slightly higher than BaseECA on the test split (mAP@50 86.6 vs 85.3, mAP@50-95 58.9 vs 58.5). Table 3 of the paper has the same order (91.4 vs 90.9 and 69.5 vs 68.9), so our result agrees with the paper's own table, even though the paper's text describes BaseECA as improving on the baseline.
- **Efficiency.** Replacing one C3 block with ECA removes 1.18 M parameters (7.03 M to 5.85 M, about 17%) and 0.9 GFLOPs (15.8 to 14.9, about 6%). Our GFLOPs match the figure the paper reports for BaseECA, which is consistent with us placing the block as the authors did in the backbone.
- **Absolute accuracy.** Our mAP is about 5 points (mAP@50) and 10 points (mAP@50-95) below the paper's. Likely causes are 30 instead of 300 epochs, a different split and different training settings; we did not test which one matters most.
- **Per class.** Most classes are within about 1 point of each other. Person_sitting has only 19 test objects, so its AP is very noisy (0.604 baseline, 0.561 BaseECA) and explains a large part of the average drop.
- **Speed.** BaseECA's measured inference time is slightly lower (3.9 vs 4.1 ms per image), but a 0.2 ms difference from a single measurement is too small to claim a speed-up.
- **Caveat.** One training run per model, so differences of about one point or less may be within run-to-run noise.

Still to answer once BaseECAx2 and BaseSE-ECA are done:

- Did the ranking of the models agree with the paper (baseline vs ECA variants)?
- Do GFLOPs and parameters match the paper? They depend only on the architecture, so a mismatch points to a different block placement.
- Why are our mAP values different (30 instead of 300 epochs, pretrained start, different split and GPU)?
- Speed vs accuracy: which model is the best trade-off for an edge device?

## 8. Inconsistencies we found in the paper

- The 9.1 MB model size is given to BaseECAx2 in the abstract and conclusion, but to BaseSE-ECA (vehicles) in Section 5.2.
- The BaseECAx2 parameter count appears as both 43.7 M and 4.37 M.
- YOLOv5s is listed with 70 M parameters; our own model summary shows 7.03 M.
- The text says BaseECA surpasses the baseline in mAP@50, but Table 3 lists the baseline higher (91.4% against 90.9%). In the paper's own numbers the attention variants save computation but do not beat the baseline's accuracy.
- BaseECAx2 is reported at 13.0 GFLOPs, lower than BaseECA (14.9). ECA blocks add almost no computation, so adding them cannot explain that drop; we could not reproduce it from the architecture drawing.

## 9. Reference

M. A. A. Adam and J. R. Tapamo, Journal of Imaging 11(8), 263, 2025. https://doi.org/10.3390/jimaging11080263
