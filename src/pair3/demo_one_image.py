# Run the authors' model on one image (screenshot for the group).
import io, requests
from PIL import Image
import supervision as sv
from rfdetr import RFDETRNano

model = RFDETRNano()
url = "https://media.roboflow.com/notebooks/examples/dog-2.jpeg"
img = Image.open(io.BytesIO(requests.get(url).content)).convert("RGB")
det = model.predict(img, threshold=0.5)

labels = [f"{c} {s:.2f}" for c, s in zip(det.class_id, det.confidence)]
out = sv.BoxAnnotator().annotate(img.copy(), det)
out = sv.LabelAnnotator().annotate(out, det, labels)
out.save("demo_one_image.png")
out   # displays in a notebook
