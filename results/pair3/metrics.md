# Pair 3 (RF-DETR): Part B metrics

Fine-tuned RF-DETR Nano (pretrained COCO checkpoint) on KITTI train (5240 images), evaluated on the KITTI **test** split (746 images).

| Metric | Value |
|---|---|
| mAP@50 | 80.08 |
| mAP@50-95 | 52.37 |
| Params | 30.17 M |
| Model size (MB) | 121.0 (file measured: checkpoint_best_total.pth) |
| FPS | 49.4 |
| GPU for FPS | Tesla T4 |

## Setup
- Epochs 10, batch size 4, grad_accum_steps 4 (effective batch 16), lr 1e-4
- rfdetr 1.13.2, Kaggle, Tesla T4, about 4.4-4.8 min per epoch (about 44 min total)
- Best checkpoint chosen by EMA validation mAP (epoch 10, val mAP@50-95 = 0.5191, mAP@50 = 0.8002)
- Test evaluation: pycocotools COCOeval (bbox), threshold 0.001, max 100 detections per image

## Notes
- FPS: batch size 1, PyTorch, 20 warm-up and 200 timed predict() calls on one image, so it includes preprocessing and PyTorch overhead. It is not comparable to TensorRT latency numbers.
- Model size is the checkpoint file as saved by the library; it may include more than the bare weights.
- The model's class ids are 0-based while the KITTI COCO file's category ids start at 1, so predictions were shifted by +1 before scoring.
- Validation mAP rose from 0.317 (epoch 1) to 0.519 (epoch 10) and was still improving.

Plots and screenshots: add them in this folder.
