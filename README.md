<div align="center">

# 🚗 Real Time Detection Showdown

**Three recent real-time object detectors, one driving dataset (KITTI).**
What does accuracy cost in model size and speed?

![Course](https://img.shields.io/badge/CSE%20429-Computer%20Vision-1f6feb)
![University](https://img.shields.io/badge/E--JUST-Fall%202026-b60205)
![Dataset](https://img.shields.io/badge/dataset-KITTI-2ea44f)
![Models](https://img.shields.io/badge/models-YOLOv5%20%7C%20RT--DETRv4%20%7C%20RF--DETR-8250df)
[![Live Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Demo-ffd21e)](https://huggingface.co/spaces/MohamedF11/realtime-detection-showdown)

<img src="docs/report/teaser.png" alt="Ground truth, YOLOv5s baseline and BaseECA predictions on KITTI" width="92%">

<sub>Left to right: ground truth, YOLOv5s baseline, BaseECA.</sub>

</div>

---

## 👥 Team

CSE 429: Computer Vision and Pattern Recognition, E-JUST, Fall 2026. Instructor: Dr. Ahmed Gomaa.

| Pair | Member | ID | Paper |
|:---:|---|:---:|---|
| 1 | Loai Nour | 120220358 | Enhancing YOLOv5 for Autonomous Driving |
| 1 | Mohamed Ibrahem | 120230230 | Enhancing YOLOv5 for Autonomous Driving |
| 2 | Youssef Mohamed Nasser | 120230199 | RT-DETRv4 |
| 2 | Amr Adel | 120230206 | RT-DETRv4 |
| 3 | Yousef Mohamed Ibrahim | 120230190 | RF-DETR |
| 3 | Yousef Hossam | 120230229 | RF-DETR |

## 🎯 Goal

Input: an RGB road image. Output: a box, class (8 KITTI classes) and confidence for every object.
Each pair reviews one paper, implements or runs it, and evaluates it on the **same KITTI split**
(5240 train / 1495 validation / **746 test** images, seed 42). Individual reviews are in [`docs/reviews/`](docs/reviews/).

## 📊 Results (KITTI test split)

| Model | mAP@50 | mAP@50-95 | Params (M) | FPS (T4) | Epochs | Scored with |
|---|:---:|:---:|:---:|:---:|:---:|---|
| YOLOv5s baseline | **86.6** | **58.9** | 7.03 | 244 (batch 32) | 30 | YOLOv5 `val.py` |
| BaseECA | 85.3 | 58.5 | 5.85 | **256** (batch 32) | 30 | YOLOv5 `val.py` |
| BaseECAx2 | 84.2 | 53.8 | 5.85 | 238 (batch 32) | 30 | YOLOv5 `val.py` |
| BaseSE-ECA | 82.5 | 54.1 | 5.88 | 233 (batch 32) | 30 | YOLOv5 `val.py` |
| RT-DETRv4-S | 61.3 | 40.6 | 10.23 | 52 (batch 1) | 5 | COCO evaluator |
| RF-DETR Nano | 80.1 | 52.4 | 30.17 | 49 (batch 1, PyTorch) | 10 | COCO evaluator |

> ⚠️ **Do not rank the families against each other from this table.** They were scored with different
> evaluators (YOLOv5 `val.py` vs the COCO evaluator), trained for different lengths (30, 5 and 10 epochs)
> and timed differently (batch 32 inference time vs batch 1 forward pass or `predict()` call).
> [`src/eval_common.py`](src/eval_common.py) is prepared to score YOLOv5 weights the same way as the
> transformers; it was not run for this submission.

Reproduction of the released checkpoints on COCO val2017: **RT-DETRv4-S 49.82 AP** (paper 49.8) and
**RF-DETR Nano 47.90 AP** (paper 48.0).

### ✨ Main findings
- **BaseECA is the best trade-off** among the YOLOv5 variants: ~17% fewer parameters and 6% fewer GFLOPs
  than the baseline for 1.3 points of mAP@50.
- **More attention did not help.** BaseECAx2 and BaseSE-ECA lose more accuracy, as in the paper.
- **Model order matches the paper's Table 3** on both metrics, but absolute accuracy is lower (30 vs 300 epochs).
  BaseECA's GFLOPs (14.9) match the paper; BaseECAx2's do not (paper 13.0, ours 14.9).
- **Both transformer checkpoints reproduced their reported COCO accuracy** (within 0.1 AP and 0.02 AP).
- Speed differences between the YOLOv5 models are within measurement noise.
- Proposal success criteria: attention variant within 2 mAP@50 points ✅, RT-DETRv4-S within 0.5 AP ✅,
  one comparison with a common evaluator and timing method ❌ (future work).

Full numbers: [Pair 1](results/pair1/metrics.md) · [Pair 2](results/pair2/metrics.md) · [Pair 3](results/pair3/metrics.md)
· 📄 **Project report:** [PDF](docs/report/report.pdf) · [Word](docs/report/report.docx)

## 🖥️ Live Demo

Try the interactive Gradio web app directly in your browser on Hugging Face Spaces:
**[🤗 Realtime Detection Showdown](https://huggingface.co/spaces/MohamedF11/realtime-detection-showdown)**

The app (`demo/app.py`) supports live image and video detection across all four YOLOv5 models with an adjustable confidence threshold. To run it locally:

```bash
git clone [https://github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5) && cd yolov5 && git checkout 7b7e2590
pip install -r requirements.txt gradio
# Append ECA and SE to models/common.py, place .pt weights in weights/, copy demo/app.py here
python app.py
```

## 📁 Repository layout

```text
docs/            paper summaries, report (docs/report), individual reviews (docs/reviews)
src/pair1/       YOLOv5 + ECA/SE notebooks (Kaggle)
src/pair2/       RT-DETRv4 scripts and notebooks
src/pair3/       RF-DETR scripts and commands
src/eval_common.py   same-evaluator scoring and FPS script (prepared, not run)
results/pair1/   metrics, logs, curves, confusion matrices
results/pair2/   metrics, logs, configs, plots
results/pair3/   metrics, logs, plots
```

## 🔁 Reproduce

- **Shared split:** the Kaggle notebook `src/pair1/pair1_baseline_baseeca_kaggle.ipynb` builds
  `kitti-showdown/yolo` and `kitti-showdown/coco` (seed 42).
- **Pair 1:** run that notebook (baseline, BaseECA), then `src/pair1/pair1_yolov5_eca_se.ipynb`
  (BaseECAx2, BaseSE-ECA) on Kaggle with two T4 GPUs.
- **Pair 2:** follow [`src/pair2/commands.md`](src/pair2/commands.md).
- **Pair 3:** follow [`src/pair3/commands.md`](src/pair3/commands.md).

## 📚 Papers

1. M. A. A. Adam and J. R. Tapamo, *Enhancing YOLOv5 for Autonomous Driving: Efficient Attention-Based Object Detection on Edge Devices*, J. Imaging 11(8), 263, 2025. https://doi.org/10.3390/jimaging11080263
2. Z. Liao et al., *RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models*, arXiv:2510.25257, 2025. https://arxiv.org/abs/2510.25257
3. I. Robinson et al., *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*, arXiv:2511.09554, 2025. https://arxiv.org/abs/2511.09554

Datasets: [KITTI](https://www.cvlibs.net/datasets/kitti/) · [COCO](https://cocodataset.org/)
