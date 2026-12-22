# Part A: evaluate pretrained RF-DETR Nano on COCO val2017 (no training).
# Run after: pip install rfdetr pycocotools supervision, and downloading val2017 + annotations.
import time
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from PIL import Image
from rfdetr import RFDETRNano

N = None   # None = all 5000 images (the run reported in the summary)
ROOT = "/kaggle/working"

model = RFDETRNano()
coco = COCO(f"{ROOT}/annotations/instances_val2017.json")
ids = sorted(coco.getImgIds())
if N:
    ids = ids[:N]

results = []
t0 = time.time()
for n, i in enumerate(ids):
    info = coco.loadImgs(i)[0]
    img = Image.open(f"{ROOT}/val2017/{info['file_name']}").convert("RGB")
    det = model.predict(img, threshold=0.001)
    order = det.confidence.argsort()[::-1][:100]   # COCO allows 100 detections per image
    for k in order:
        x1, y1, x2, y2 = det.xyxy[k]
        results.append({"image_id": i,
                        "category_id": int(det.class_id[k]),
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "score": float(det.confidence[k])})
    if n % 50 == 0:
        print(n, "images done", round(time.time() - t0), "s")

print("predictions:", len(results))
E = COCOeval(coco, coco.loadRes(results), "bbox")
E.params.imgIds = ids
E.evaluate(); E.accumulate(); E.summarize()
print("AP =", E.stats[0] * 100, " AP50 =", E.stats[1] * 100)
