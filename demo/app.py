import time
import tempfile
from pathlib import Path
import cv2
import numpy as np
import torch
import gradio as gr

from models.experimental import attempt_load
from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_boxes
from utils.plots import Annotator, colors

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHTS_DIR = Path("weights")
AVAILABLE_MODELS = sorted([p.name for p in WEIGHTS_DIR.glob("*.pt")])
MODEL_CACHE = {}

if not AVAILABLE_MODELS:
    raise FileNotFoundError("Put your .pt files inside the yolov5/weights/ folder first.")


def get_model(model_name):
    if model_name not in MODEL_CACHE:
        model = attempt_load(str(WEIGHTS_DIR / model_name), device=DEVICE, fuse=True).float().eval()
        MODEL_CACHE[model_name] = model
    return MODEL_CACHE[model_name]


@torch.inference_mode()
def infer_frame(frame_rgb, model, conf_thres):
    img = letterbox(frame_rgb, 640, auto=False)[0]
    tensor = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).to(DEVICE).float()[None] / 255.0

    t0 = time.perf_counter()
    pred = model(tensor)[0]
    det = non_max_suppression(pred, conf_thres, 0.45, max_det=100)[0]
    ms = (time.perf_counter() - t0) * 1000

    annotator = Annotator(frame_rgb.copy(), line_width=2)
    counts = {}
    if len(det):
        det[:, :4] = scale_boxes(tensor.shape[2:], det[:, :4], frame_rgb.shape).round()
        for *xyxy, conf, cls in det:
            c = int(cls)
            name = model.names[c]
            counts[name] = counts.get(name, 0) + 1
            annotator.box_label(xyxy, f"{name} {conf:.2f}", color=colors(c, True))

    return annotator.result(), ms, counts


def predict_image(image_rgb, model_name, conf_thres):
    if image_rgb is None:
        return None, "Upload an image to run detection."
    model = get_model(model_name)
    out_img, ms, counts = infer_frame(image_rgb, model, conf_thres)
    summary = f"**Model:** `{model_name}` | **Device:** `{DEVICE}` | **Inference:** `{ms:.1f} ms` ({1000/max(ms,1e-3):.1f} FPS)\n\n"
    summary += "**Detected:** " + (", ".join(f"{k}: {v}" for k, v in counts.items()) if counts else "None")
    return out_img, summary


def predict_video(video_path, model_name, conf_thres):
    if not video_path:
        return None, "Upload a short MP4 video to run detection."
    model = get_model(model_name)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    times = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        out_rgb, ms, _ = infer_frame(frame_rgb, model, conf_thres)
        times.append(ms)
        writer.write(cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))

    cap.release()
    writer.release()
    avg_ms = float(np.mean(times)) if times else 0.0
    return out_path, f"Processed **{len(times)} frames** with `{model_name}` — Avg inference: **{avg_ms:.1f} ms/frame**"


with gr.Blocks(title="Real-Time Detection Showdown") as demo:
    gr.Markdown("# Real-Time Detection Showdown — Live KITTI Demo")
    with gr.Row():
        model_dd = gr.Dropdown(choices=AVAILABLE_MODELS, value=AVAILABLE_MODELS[0], label="Model Checkpoint")
        conf_slider = gr.Slider(0.10, 0.90, value=0.25, step=0.05, label="Confidence Threshold")

    with gr.Tab("Image Detection"):
        with gr.Row():
            img_in = gr.Image(type="numpy", label="Input Road Image")
            img_out = gr.Image(type="numpy", label="Detections")
        img_info = gr.Markdown()
        img_btn = gr.Button("Detect Objects", variant="primary")
        img_btn.click(predict_image, [img_in, model_dd, conf_slider], [img_out, img_info])

    with gr.Tab("Video Detection"):
        with gr.Row():
            vid_in = gr.Video(label="Input Driving Video (MP4)")
            vid_out = gr.Video(label="Annotated Video")
        vid_info = gr.Markdown()
        vid_btn = gr.Button("Run Video Detection", variant="primary")
        vid_btn.click(predict_video, [vid_in, model_dd, conf_slider], [vid_out, vid_info])

if __name__ == "__main__":
    demo.launch()
