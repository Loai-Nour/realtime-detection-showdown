<div align="center">

# 🚗 Real Time Detection Showdown

**Three recent real-time object detectors, one driving dataset (KITTI).**
What does accuracy cost in model size and speed?

![Course](https://img.shields.io/badge/CSE%20429-Computer%20Vision-1f6feb)
![University](https://img.shields.io/badge/E--JUST-Fall%202026-b60205)
![Dataset](https://img.shields.io/badge/dataset-KITTI-2ea44f)
![Models](https://img.shields.io/badge/models-YOLOv5%20%7C%20RT--DETRv4%20%7C%20RF--DETR-8250df)
[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-ffd21e)](https://huggingface.co/spaces/MohamedF11/realtime-detection-showdown)

<a href="docs/Detection%20Showdown%20Poster%20A0.pdf">
  <img src="docs/poster-a0.png" alt="Project poster: method, per-paper results, paper comparison and the unified KITTI benchmark" width="100%">
</a>

<sub>Project poster. Click it to open the full-resolution A0 PDF.</sub>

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
(5240 train / 1495 validation / **746 test** images, 4,075 objects, seed 42). Individual reviews are in [`docs/reviews/`](docs/reviews/).

## 📊 Unified Results (KITTI test split)

All six models were evaluated under a single unified protocol ([`notebooks/kitti_common_eval.ipynb`](notebooks/kitti_common_eval.ipynb)):
**`pycocotools`** (`maxDets=100`) for accuracy and **Batch-1 Tesla T4** timing for both forward-pass and end-to-end FPS.

| Model | mAP@50 | mAP@50-95 | mAP@75 | Params (M) | Fwd FPS (T4, b=1) | End-to-End FPS (T4, b=1) | Epochs |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **YOLOv5s baseline** | **87.3** | **57.9** | **65.0** | 7.03 | 103.8 | 85.6 | 30 |
| **BaseECA** | 85.9 | 57.1 | 63.1 | **5.85** | **104.1** | **87.2** | 30 |
| **BaseECAx2** | 83.2 | 53.0 | 60.4 | 5.85 | 97.2 | 83.1 | 30 |
| **BaseSE-ECA** | 83.1 | 53.2 | 58.9 | 5.88 | 100.6 | 84.5 | 30 |
| **RT-DETRv4-S** | 61.5 | 40.6 | 46.0 | 10.23 | 51.4 | 41.4 | 5 |
| **RF-DETR Nano** | 80.1 | 52.2 | 57.8 | 30.17 | 57.4 | 49.3 | 10 |

> ℹ️ **Comparability note:** The evaluator (`pycocotools`) and Batch-1 T4 timing protocol are fully unified across all six models; only training schedules still differ (30 vs. 5 vs. 10 epochs).

Reproduction of the released checkpoints on COCO val2017: **RT-DETRv4-S 49.82 AP** (paper 49.8) and
**RF-DETR Nano 47.90 AP** (paper 48.0).

### ✨ Main findings
- **BaseECA is the best overall trade-off:** ~17% fewer parameters and 6% fewer GFLOPs than the baseline for 1.4 points of mAP@50 (`pycocotools`), **fastest overall at 87.2 end-to-end FPS**, and outperforms the baseline on small objects (`AP_small`: **45.4%** vs. 44.4%).
- **More attention did not help.** BaseECAx2 and BaseSE-ECA lose more accuracy, matching the paper's trend.
- **Model order matches the paper's Table 3**, though absolute accuracy is lower (30 vs. 300 epochs). BaseECA's GFLOPs (14.9) match the paper; BaseECAx2's do not (paper 13.0, ours 14.9).
- **Both transformer checkpoints reproduced their reported COCO accuracy** (within 0.10 AP and 0.02 AP).
- **True Batch-1 speed gap:** On the same Tesla T4, YOLOv5 variants run **1.7×–2.1× faster** end-to-end than RF-DETR Nano (49.3 FPS) and RT-DETRv4-S (41.4 FPS).
- **Proposal success criteria (all 3 met):** attention variant within 2 mAP@50 points ✅, RT-DETRv4-S within 0.5 AP ✅, unified evaluator and Batch-1 timing ✅.

- 📊 **Full numbers:** [Unified Common Eval](results/common_eval.md) ([CSV](results/common_eval.csv)) · [Pair 1](results/pair1/metrics.md) · [Pair 2](results/pair2/metrics.md) · [Pair 3](results/pair3/metrics.md)
- 📄 **Project report:** [PDF](docs/report/report.pdf) · [Word](docs/report/report.docx)
- 🖼️ **Deliverables:** [Poster A0 (PDF)](docs/Detection%20Showdown%20Poster%20A0.pdf) · [Poster 16:9 (PDF)](docs/Detection%20Showdown%20Poster%2016x9.pdf) · [Slides (PPTX)](docs/deliverables/Real-Time-Detection-Showdown-Unified.pptx) · [2-Minute Summary Video](video/)

## 🖥️ Live Demo

Try all four YOLOv5 models live in your browser (image and video detection with an adjustable confidence threshold):  
👉 **[Launch Live Demo on Hugging Face Spaces](https://huggingface.co/spaces/MohamedF11/realtime-detection-showdown)**

To run [`demo/app.py`](demo/app.py) locally:

```bash
git clone https://github.com/ultralytics/yolov5 && cd yolov5 && git checkout 7b7e2590
pip install -r requirements.txt gradio
# Append ECA and SE to models/common.py, place .pt weights in weights/, copy demo/app.py here
python app.py
```

## 📁 Repository layout

```text
demo/                Gradio live demo app (app.py)
docs/                paper summaries, report (docs/report/), reviews (docs/reviews/),
                     posters (docs/), presentation slides (docs/deliverables/)
notebooks/           unified Kaggle evaluation notebook (kitti_common_eval.ipynb)
results/             unified benchmark (common_eval.md, common_eval.csv) and per-pair metrics/plots
src/pair1/           YOLOv5 + ECA/SE notebooks (Kaggle)
src/pair2/           RT-DETRv4 scripts and notebooks
src/pair3/           RF-DETR scripts and commands
src/eval_common.py   same-evaluator scoring and FPS script
video/               2-minute project summary video
```

## 🔁 Reproduce

- **Shared split:** `src/pair1/pair1_baseline_baseeca_kaggle.ipynb` builds `kitti-showdown/yolo` and `kitti-showdown/coco` (seed 42).
- **Pair 1:** run that notebook (baseline, BaseECA), then `src/pair1/pair1_yolov5_eca_se.ipynb` (BaseECAx2, BaseSE-ECA) on Kaggle with two T4 GPUs.
- **Pair 2:** follow [`src/pair2/commands.md`](src/pair2/commands.md).
- **Pair 3:** follow [`src/pair3/commands.md`](src/pair3/commands.md).
- **Unified evaluation:** run [`notebooks/kitti_common_eval.ipynb`](notebooks/kitti_common_eval.ipynb) on a Kaggle T4 GPU to regenerate `results/common_eval.csv` and `results/common_eval.md`.

## 📚 Papers

1. M. A. A. Adam and J. R. Tapamo, *Enhancing YOLOv5 for Autonomous Driving: Efficient Attention-Based Object Detection on Edge Devices*, J. Imaging 11(8), 263, 2025. [https://doi.org/10.3390/jimaging11080263](https://doi.org/10.3390/jimaging11080263)
2. Z. Liao et al., *RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models*, arXiv:2510.25257, 2025. [https://arxiv.org/abs/2510.25257](https://arxiv.org/abs/2510.25257)
3. I. Robinson et al., *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*, arXiv:2511.09554, 2025. [https://arxiv.org/abs/2511.09554](https://arxiv.org/abs/2511.09554)

Datasets: [KITTI](https://www.cvlibs.net/datasets/kitti/) · [COCO](https://cocodataset.org/)