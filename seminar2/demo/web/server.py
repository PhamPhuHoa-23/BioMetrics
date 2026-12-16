"""Web demo backend: FastAPI serving the custom front end and a JSON API.

  pip install -r seminar2/demo/web/requirements.txt
  python seminar2/demo/web/server.py --repo docs/UniDefense --ckpt v1_fsl_best_s2022.bin [--device auto|cpu|cuda]
  # open http://127.0.0.1:8000

API
  GET  /api/info     model card (name, data, default threshold, measured results)
  POST /api/predict  multipart: image (file), threshold (float), cropped ("1" to skip face detection)
                     -> {found, spoof_prob, label, threshold, box, face_jpeg_b64, latency_ms, size}
"""
import argparse
import base64
import os
import re
import sys
import time

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import infer  # noqa: E402

DEFAULT_THR = 0.057
INFO = {
    "model": "FSL (Cao & Ma, WACV 2025), official code, reproduced by Nhom 01",
    "checkpoint": "fsl_nuaa_best_s2022.bin",
    "train_data": "NUAA Photograph Imposter (printed-photo attacks, train split: subjects 0001-0009)",
    "default_threshold": DEFAULT_THR,
    "threshold_note": "EER point on the NUAA training split",
    "results": {"test_auc": 97.34, "test_hter_at_default": 7.97, "test_apcer_at_default": 15.93, "test_bpcer_at_default": 0.0},
    "limits": [
        "Trained only on printed-photo attacks: replay (screen) and mask attacks were never seen.",
        "Trained on 9 people and one camera: other cameras and lighting can shift the scores.",
        "Most errors are spoofs that get through (APCER), the security-critical error type.",
    ],
}


class NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-store, max-age=0"
        return resp


def create_app(model, dev, ckpt_name=None, warmup=True):
    app = FastAPI(title="FSL anti-spoofing demo")
    det = infer.make_detector()
    INFO["detector"] = type(det).__name__
    INFO["device"] = str(dev)
    if ckpt_name:
        INFO["checkpoint"] = ckpt_name
    if warmup:
        infer.spoof_prob(model, np.zeros((256, 256, 3), dtype=np.uint8), dev)
    static_dir = os.path.join(HERE, "static")
    app.mount("/static", NoCacheStaticFiles(directory=static_dir), name="static")

    @app.get("/")
    def index():
        html_path = os.path.join(static_dir, "index.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        for asset in ("style.css", "app.js"):
            ver = int(os.path.getmtime(os.path.join(static_dir, asset)))
            html = re.sub(
                rf'(/static/{re.escape(asset)})(?:\?v=[^"]*)?',
                rf"\1?v={ver}",
                html,
            )
        return HTMLResponse(html, headers={"Cache-Control": "no-store, max-age=0"})

    @app.get("/api/info")
    def info():
        return INFO

    @app.post("/api/predict")
    async def predict(image: UploadFile = File(...), threshold: float = Form(DEFAULT_THR), cropped: str = Form("0")):
        t0 = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(await image.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return JSONResponse({"error": "cannot decode image"}, status_code=400)
        h, w = img.shape[:2]
        if cropped == "1":
            face, box = img, [0, 0, w, h]
        else:
            face, box = infer.crop(img, det)
            if face is None:
                return {"found": False, "size": [w, h], "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        p = infer.spoof_prob(model, face, dev)
        ok, buf = cv2.imencode(".jpg", cv2.resize(face, (224, 224)), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return {
            "found": True, "spoof_prob": round(float(p), 4), "threshold": threshold,
            "label": "spoof" if p >= threshold else "live", "box": [int(v) for v in box], "size": [w, h],
            "face_jpeg_b64": base64.b64encode(buf.tobytes()).decode(),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--no-warmup", action="store_true", help="skip the startup warmup pass")
    a = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    ckpt_name = os.path.basename(a.ckpt) if a.ckpt else None
    app = create_app(infer.load(a.repo, a.ckpt, dev), dev, ckpt_name=ckpt_name, warmup=not a.no_warmup)
    print(f"LiveCheck ready on http://{a.host}:{a.port} (device={dev}, detector={INFO['detector']}, ckpt={INFO['checkpoint']})", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
