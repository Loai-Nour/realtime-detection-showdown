# Pair 3: RF-DETR Part A commands

Environment: Kaggle notebook, GPU Tesla T4, rfdetr 1.13.2
Images evaluated: 5000 (COCO val2017), threshold 0.001, max 100 detections per image

## Commands
```
pip install -q rfdetr pycocotools supervision
wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q val2017.zip
unzip -q -o annotations_trainval2017.zip
python eval_coco.py        # same code as the notebook cell, with N = None
```

## Model and evaluation
Model: RFDETRNano() with the pretrained COCO checkpoint, model.predict(img, threshold=0.001)
Evaluation: pycocotools COCOeval, iouType "bbox", over all 5000 val2017 image ids

## Result
Paper AP: 48.0 | Our AP: 47.90 | AP50: 66.84 | Difference: -0.10

---

# Part B commands (KITTI fine-tuning)

Data: shared conversion cell (seed 42), test 746 / val 1495 / train 5240, COCO format in /kaggle/working/kitti-showdown/coco
```
pip install -q "rfdetr[train,loggers]"
python train_eval_kitti.py
```
Training: RFDETRNano().train(dataset_dir=..., epochs=10, batch_size=4, grad_accum_steps=4, lr=1e-4)
Environment: Kaggle, Tesla T4, rfdetr 1.13.2
Result on KITTI test: mAP@50 = 80.08, mAP@50-95 = 52.37, params 30.17 M, checkpoint 121.0 MB, FPS 49.4
