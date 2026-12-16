"""Web demo backend: FastAPI serving the LiveCheck front end and JSON API.

  python seminar2/demo/run_demo.py --device auto --port 8088

API
  GET  /api/info     active model card, available models, sample list, team info
  POST /api/predict  multipart: image (file), threshold (float), cropped ("1"), model_id (optional)
                     -> {found, spoof_prob, label, threshold, box, face_jpeg_b64, latency_ms, size, model_id}
"""
import argparse
import base64
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(HERE))
import infer  # noqa: E402

DEFAULT_THR = 0.057

TEAM_INFO = {
    "group": "Nhóm 01",
    "course": "CSC14112, Sinh trắc học",
    "school": "ĐH Khoa học Tự nhiên, ĐHQG-HCM",
    "members": [
        {"name": "Phạm Phú Hòa", "mssv": "23122030", "role": "Trưởng nhóm"},
        {"name": "Huỳnh Trung Kiệt", "mssv": "23122039", "role": "Thành viên"},
        {"name": "Đào Sỹ Duy Minh", "mssv": "23122041", "role": "Thành viên"},
        {"name": "Trần Chí Nguyên", "mssv": "23122044", "role": "Thành viên"},
        {"name": "Nguyễn Lâm Phú Quý", "mssv": "23122048", "role": "Thành viên"},
    ],
}

SAMPLE_SPECS = [
    {
        "id": "live_natural",
        "file": "live_natural.jpg",
        "label": "Người thật",
        "expected": "live",
        "attack": "Selfie thật",
        "note": "Unidata anti-spoofing (CC BY-NC-ND 4.0)",
    },
    {
        "id": "spoof_print_paper",
        "file": "spoof_print_paper.jpg",
        "label": "Ảnh in A4",
        "expected": "spoof",
        "attack": "Ảnh in giấy A4",
        "note": "Unidata printouts (CC BY-NC-ND 4.0)",
    },
    {
        "id": "spoof_print_cutout",
        "file": "spoof_print_cutout.jpg",
        "label": "In cắt rời",
        "expected": "spoof",
        "attack": "Ảnh in cắt mắt",
        "note": "Unidata cut-out printouts (CC BY-NC-ND 4.0)",
    },
    {
        "id": "spoof_screen_replay",
        "file": "spoof_screen_replay.jpg",
        "label": "Màn hình",
        "expected": "spoof",
        "attack": "Phát lại màn hình",
        "note": "Unidata replay (CC BY-NC-ND 4.0)",
    },
    {
        "id": "spoof_3d_mask",
        "file": "spoof_3d_mask.jpg",
        "label": "Mặt nạ 3D",
        "expected": "spoof",
        "attack": "Ma-nơ-canh 3D",
        "note": "Axon Labs 3D Mannequin (CC BY-NC 4.0)",
    },
]

INFO = {
    "model": "FSL (Cao & Ma, WACV 2025), official code, reproduced by Nhom 01",
    "checkpoint": "v1_fsl_best_s2022.bin",
    "train_data": "NUAA (ảnh in, 9 người, 1 camera)",
    "default_threshold": DEFAULT_THR,
    "threshold_note": "EER trên tập huấn luyện NUAA",
    "results": {
        "test_auc": 97.34,
        "test_hter_at_default": 7.97,
        "test_apcer_at_default": 15.93,
        "test_bpcer_at_default": 0.0,
    },
    "limits": [
        "Chỉ học ảnh in (NUAA, 9 người), chưa bao phủ màn hình hay mặt nạ 3D.",
        "Đổi camera hoặc ánh sáng có thể làm lệch ngưỡng quyết định 0.057.",
        "Xử lý cục bộ trên máy demo, không lưu ảnh người dùng.",
    ],
}


def _discover_models(default_model, default_ckpt: str, dev: str):
    """Build model registry: active official FSL + auto-discovered trained .pt checkpoints."""
    cache_dir = Path(REPO_ROOT) / "seminar2" / "results" / ".demo_cache"
    loaded: dict[str, tuple[object, str]] = {"fsl_paper": (default_model, "fsl")}
    catalog = [
        {
            "id": "fsl_paper",
            "name": "FSL gốc (WACV 2025)",
            "short": "FSL gốc",
            "ready": True,
            "params": "12.02M",
            "flops": "6.42 GFLOPs",
            "dataset": "NUAA (ảnh in)",
            "checkpoint": default_ckpt,
            "default_threshold": DEFAULT_THR,
            "summary": "Mã gốc Cao & Ma (DFM 8 vòng, SIM theo lô, còn 2 tầng giải mã thừa lúc chạy).",
            "results": INFO["results"],
        }
    ]

    # Auto-detect optional trained SynthASpoof checkpoints in gitignored .demo_cache/
    optional_specs = [
        (
            "fsl_improved",
            "FSL cải tiến (Nhóm 01)",
            "FSL cải tiến",
            "7.87M",
            "4.81 GFLOPs",
            "fsl_improved_*.pt",
            "Khối lọc phổ nhẹ 0.57M, SIM đơn ảnh giữ pha (bất biến lô), cắt 2 tầng giải mã thừa.",
        ),
        (
            "erm_resnet18",
            "Baseline ResNet-18",
            "ResNet-18",
            "11.18M",
            "3.64 GFLOPs",
            "erm_*.pt",
            "Mô hình đối chứng chuẩn không có nhánh tần số (ERM).",
        ),
    ]

    for mid, name, short, params, flops, pattern, summary in optional_specs:
        hits = sorted(cache_dir.glob(pattern)) if cache_dir.is_dir() else []
        ready = False
        ckpt_label = "Đang chờ huấn luyện SynthASpoof"
        thr_val = 0.5
        if hits:
            ckpt_path = hits[-1]
            try:
                blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if mid == "erm_resnet18":
                    net = torchvision.models.resnet18(weights=None)
                    net.fc = torch.nn.Linear(512, 2)
                    net.load_state_dict(blob["model"])
                    loaded[mid] = (net.eval().to(dev), "erm")
                else:
                    from seminar2.models import build_fsl_model

                    net = build_fsl_model("fsl_improved")
                    net.load_state_dict(blob["model"])
                    loaded[mid] = (net.eval().to(dev), "fsl")
                ready = True
                ckpt_label = ckpt_path.name
                thr_val = float(blob.get("dev_eer_threshold", 0.5))
            except Exception:
                ready = False
        catalog.append(
            {
                "id": mid,
                "name": name,
                "short": short,
                "ready": ready,
                "params": params,
                "flops": flops,
                "dataset": "SynthASpoof (Print + Replay)" if ready else "Chưa có trọng số",
                "checkpoint": ckpt_label,
                "default_threshold": round(thr_val, 3),
                "summary": summary,
                "results": INFO["results"] if not ready else INFO["results"],
            }
        )
    return loaded, catalog


def _samples_dir() -> Path:
    """Local gitignored directory for real licensed demo samples (never committed to GitHub)."""
    return Path(REPO_ROOT) / "seminar2" / "results" / ".demo_samples"


def _list_samples() -> list[dict]:
    samples_dir = _samples_dir()
    out = []
    for spec in SAMPLE_SPECS:
        p = samples_dir / spec["file"]
        if p.is_file():
            out.append(
                {
                    "id": spec["id"],
                    "label": spec["label"],
                    "expected": spec["expected"],
                    "attack": spec["attack"],
                    "note": spec["note"],
                    "url": f"/api/sample-image/{spec['file']}",
                }
            )
    return out


@torch.no_grad()
def _score_face(model, kind: str, face: np.ndarray, dev: str) -> float:
    if kind == "erm":
        img = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), (256, 256)).astype(np.float32) / 255.0
        x = torch.from_numpy((img - 0.5) / 0.5).permute(2, 0, 1)[None].to(dev)
        return float(torch.softmax(model(x), dim=1)[0, 1].item())
    return float(infer.spoof_prob(model, face, dev))


class NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-store, max-age=0"
        return resp


def create_app(model, dev, ckpt_name=None, warmup=True):
    app = FastAPI(title="LiveCheck Face Anti-Spoofing Demo")
    det = infer.make_detector()
    INFO["detector"] = type(det).__name__
    INFO["device"] = str(dev)
    if ckpt_name:
        INFO["checkpoint"] = ckpt_name
    if warmup:
        infer.spoof_prob(model, np.zeros((256, 256, 3), dtype=np.uint8), dev)

    static_dir = os.path.join(HERE, "static")
    loaded_models, model_catalog = _discover_models(model, INFO["checkpoint"], str(dev))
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
        payload = dict(INFO)
        payload["active_model"] = "fsl_paper"
        payload["models"] = model_catalog
        payload["samples"] = _list_samples()
        payload["team"] = TEAM_INFO
        return JSONResponse(payload, headers={"Cache-Control": "no-store, max-age=0"})

    @app.get("/api/sample-image/{filename}")
    def sample_image(filename: str):
        allowed = {s["file"] for s in SAMPLE_SPECS}
        if filename not in allowed:
            return JSONResponse({"error": "not found"}, status_code=404)
        p = _samples_dir() / filename
        if not p.is_file():
            return JSONResponse({"error": "sample not downloaded locally"}, status_code=404)
        return FileResponse(str(p), media_type="image/jpeg", headers={"Cache-Control": "no-store, max-age=0"})

    @app.post("/api/predict")
    async def predict(
        image: UploadFile = File(...),
        threshold: float = Form(DEFAULT_THR),
        cropped: str = Form("0"),
        model_id: str = Form("fsl_paper"),
    ):
        t0 = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(await image.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return JSONResponse({"error": "cannot decode image"}, status_code=400)
        h, w = img.shape[:2]
        if cropped == "1":
            face, crop_box, tight_box = img, [0, 0, w, h], [0, 0, w, h]
        else:
            face, crop_box, tight_box = infer.crop_with_face_box(img, det)
            if face is None:
                return {"found": False, "size": [w, h], "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        chosen_id = model_id if model_id in loaded_models else "fsl_paper"
        net, kind = loaded_models[chosen_id]
        p = _score_face(net, kind, face, str(dev))
        ok, buf = cv2.imencode(".jpg", cv2.resize(face, (224, 224)), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return {
            "found": True,
            "model_id": chosen_id,
            "spoof_prob": round(float(p), 4),
            "threshold": threshold,
            "label": "spoof" if p >= threshold else "live",
            "box": [int(v) for v in tight_box],
            "crop_box": [int(v) for v in crop_box],
            "size": [w, h],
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
