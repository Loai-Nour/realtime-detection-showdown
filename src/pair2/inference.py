import urllib.request
from PIL import Image, ImageDraw, ImageFont
from common import ROOT, OUT, load, torch
from torchvision.transforms import functional as F
from engine.data.dataset.coco_dataset import mscoco_category2name,mscoco_label2category

@torch.no_grad()
def predict():
    device="cuda" if torch.cuda.is_available() else "cpu"
    path=ROOT/"bus.jpg"
    if not path.exists():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/bus.jpg",path)
    image=Image.open(path).convert("RGB")
    cfg=load("coco")
    model=cfg.model.deploy().eval().to(device)
    post=cfg.postprocessor.deploy().eval().to(device)
    x=F.to_tensor(F.resize(image,[640,640])).unsqueeze(0).to(device)
    labels,boxes,scores=post(model(x),torch.tensor([image.size],device=device))
    draw=ImageDraw.Draw(image)
    font=ImageFont.load_default(size=20)
    for label,box,score in zip(labels[0].tolist(),boxes[0].tolist(),scores[0].tolist()):
        if score<0.5: continue
        name=mscoco_category2name[mscoco_label2category[label]]
        caption=f"{name} {score:.2f}"
        print(caption,box)
        draw.rectangle(box,outline="#00edbf",width=4)
        pos=(min(box[0]+3,image.width-140),max(box[1]-23,0))
        draw.rectangle(draw.textbbox(pos,caption,font=font),fill="#00edbf")
        draw.text(pos,caption,font=font,fill="#102638")
    (OUT/"screenshots").mkdir(exist_ok=True)
    image.save(OUT/"screenshots/detection.png")

if __name__=="__main__": predict()
