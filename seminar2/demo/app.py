"""Web demo (Gradio) for the reproduced FSL face anti-spoofing model.

Upload a photo or take one with the webcam; the app finds the largest face,
enlarges the box 1.3x (as in the paper's preprocessing), scores it with the
FSL model and shows LIVE or SPOOF with the spoof probability.

  pip install -r seminar2/demo/requirements_demo.txt
  python seminar2/demo/app.py --repo docs/UniDefense --ckpt fsl_nuaa_best_s2022.bin
  # then open http://127.0.0.1:7860 ; add --share for a temporary public link

Default threshold 0.057 = EER point on the NUAA training split for the
seed-2022 checkpoint (see seminar2/results/nuaa_20261111/RESULTS.md).
The checkpoint was trained on NUAA only (printed-photo attacks, 15 people), so
expect errors on other cameras and on replay or mask attacks.
"""
import argparse
import os
import sys

import cv2
import gradio as gr
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer  # noqa: E402

DEFAULT_THR = 0.057


def build(model, dev):
    det = cv2.CascadeClassifier(infer.HAAR)

    def predict(image, threshold, already_cropped):
        if image is None:
            return None, "Chưa có ảnh.", {}
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        if already_cropped:
            face = bgr
        else:
            face, _ = infer.crop(bgr, det)
            if face is None:
                return None, "Không tìm thấy khuôn mặt. Thử ảnh rõ mặt hơn, hoặc tick 'Ảnh đã cắt sẵn khuôn mặt'.", {}
        p = infer.spoof_prob(model, face, dev)
        label = "SPOOF (mặt giả)" if p >= threshold else "LIVE (người thật)"
        text = f"**{label}**  \nXác suất giả: {p:.3f}  \nNgưỡng: {threshold:.3f}"
        return cv2.cvtColor(face, cv2.COLOR_BGR2RGB), text, {"SPOOF": float(p), "LIVE": float(1 - p)}

    with gr.Blocks(title="FSL face anti-spoofing demo") as demo:
        gr.Markdown(
            "## Demo chống giả mạo khuôn mặt (FSL, Cao & Ma, WACV 2025)\n"
            "Mô hình nhóm 01 huấn luyện lại từ mã gốc trên bộ NUAA (chỉ có tấn công ảnh in). "
            "Tải ảnh lên hoặc chụp bằng webcam.")
        with gr.Row():
            with gr.Column():
                img = gr.Image(sources=["upload", "webcam"], type="numpy", label="Ảnh đầu vào")
                thr = gr.Slider(0.0, 1.0, value=DEFAULT_THR, step=0.001, label="Ngưỡng (≥ ngưỡng là SPOOF)")
                cropped = gr.Checkbox(False, label="Ảnh đã cắt sẵn khuôn mặt (bỏ bước dò mặt)")
                btn = gr.Button("Kiểm tra", variant="primary")
            with gr.Column():
                face = gr.Image(label="Khuôn mặt đã cắt (đầu vào của mô hình)")
                verdict = gr.Markdown()
                probs = gr.Label(num_top_classes=2, label="Xác suất")
        btn.click(predict, [img, thr, cropped], [face, verdict, probs], api_name="predict")
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path to the UniDefense checkout")
    ap.add_argument("--ckpt", required=True, help="best_model.bin from training")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="temporary public gradio.live link")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    build(infer.load(a.repo, a.ckpt, dev), dev).launch(server_name="127.0.0.1", server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
