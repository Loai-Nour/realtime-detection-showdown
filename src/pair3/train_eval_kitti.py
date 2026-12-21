# Part B: fine-tune RF-DETR Nano on KITTI (COCO format from the shared conversion cell) and evaluate on TEST.
# pip install -q "rfdetr[train,loggers]" pycocotools
import os, time, torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from rfdetr import RFDETRNano

DATA = "/kaggle/working/kitti-showdown/coco"      # has train/ valid/ test/ each with _annotations.coco.json
OUT = "/kaggle/working/rfdetr_out"

model = RFDETRNano()
model.train(dataset_dir=DATA, epochs=10, batch_size=4, grad_accum_steps=4, lr=1e-4, output_dir=OUT)

# ---- evaluate on the TEST split ----
T = f"{DATA}/test"
coco = COCO(f"{T}/_annotations.coco.json")
ids = sorted(coco.getImgIds())
raw = []
for i in ids:
    info = coco.loadImgs(i)[0]
    img = Image.open(f"{T}/{info['file_name']}").convert("RGB")
    det = model.predict(img, threshold=0.001)
    for k in det.confidence.argsort()[::-1][:100]:
        x1, y1, x2, y2 = det.xyxy[k]
        raw.append((i, int(det.class_id[k]), float(x1), float(y1), float(x2 - x1), float(y2 - y1), float(det.confidence[k])))

OFFSET = 1   # model class ids are 0-based, KITTI category ids start at 1
res = [{"image_id": a, "category_id": c + OFFSET, "bbox": [x, y, w, h], "score": s} for a, c, x, y, w, h, s in raw]
E = COCOeval(coco, coco.loadRes(res), "bbox")
E.params.imgIds = ids
E.evaluate(); E.accumulate(); E.summarize()
print("mAP@50-95 =", E.stats[0] * 100, " mAP@50 =", E.stats[1] * 100)

# ---- params, size, FPS ----
CKPT = f"{OUT}/checkpoint_best_total.pth"
print("params (M):", sum(p.numel() for p in model.model.model.parameters()) / 1e6)
print("checkpoint size (MB):", os.path.getsize(CKPT) / 1e6)
img = Image.open(f"{T}/{coco.loadImgs(ids[0])[0]['file_name']}").convert("RGB")
for _ in range(20): model.predict(img, threshold=0.5)
torch.cuda.synchronize(); t0 = time.time()
for _ in range(200): model.predict(img, threshold=0.5)
torch.cuda.synchronize()
print("FPS:", 200 / (time.time() - t0))
