"""Score YOLOv5 weights the same way as Pair 2 (pycocotools AP, batch-1 FPS).

1) In the yolov5 folder, for each model:
   python val.py --weights <best.pt> --data kitti.yaml --task test --img 640 \
       --conf-thres 0.001 --save-json --name coco_<model>
2) python eval_common.py ap <best_predictions.json> <coco/test/_annotations.coco.json>
3) On a Tesla T4: python eval_common.py fps <best.pt> <yolov5 folder>
"""
import json
import sys
import time
from pathlib import Path


def ap(pred_file, gt_file):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(gt_file)
    # val.py uses the file name as image_id and 0-based classes;
    # the team COCO file uses 1..N image ids and 1..8 categories.
    ids = {int(Path(i["file_name"]).stem): i["id"] for i in gt.dataset["images"]}
    preds = json.loads(Path(pred_file).read_text())
    for p in preds:
        p["image_id"] = ids[int(p["image_id"])]
        p["category_id"] += 1
    e = COCOeval(gt, gt.loadRes(preds), "bbox")
    e.evaluate()
    e.accumulate()
    e.summarize()
    print({k: round(100 * float(v), 2) for k, v in zip(("AP", "AP50", "AP75"), e.stats)})


def fps(weights, yolov5_dir):
    sys.path.insert(0, yolov5_dir)
    import torch
    from models.experimental import attempt_load

    model = attempt_load(weights, device=torch.device("cuda"), fuse=True).float().eval()
    x = torch.rand(1, 3, 640, 640, device="cuda")
    with torch.no_grad():
        for _ in range(30):
            model(x)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(200):
            model(x)
        torch.cuda.synchronize()
    print(torch.cuda.get_device_name(0), "FPS:", round(200 / (time.perf_counter() - start), 1))


if __name__ == "__main__":
    {"ap": ap, "fps": fps}[sys.argv[1]](*sys.argv[2:4])
