"""Web demo backend: FastAPI serving the LiveCheck front end and JSON API.

  python seminar2/demo/run_demo.py --device auto --port 8088

API
  GET  /api/info     active model card, available models, sample list, team info
  POST /api/predict  multipart: image (file), threshold (float), cropped ("1"), model_id (optional)
                     -> {found, spoof_prob, label, threshold, box, face_jpeg_b64, latency_ms, size, model_id}

Face verification behind the PAD gate (see seminar2/demo/verify.py and README_VERIFY.md):
  GET    /api/gallery          enabled?, threshold + source, template size, enrolled names
  POST   /api/enroll           image, name [, threshold, cropped, model_id]  (PAD must say live)
  POST   /api/verify           image, name [, threshold, match_threshold, cropped, model_id]   1:1
  POST   /api/identify         image [, threshold, match_threshold, cropped, model_id, top_k]  1:N
  DELETE /api/gallery/{name}   remove one identity;  POST /api/gallery/clear  remove all
"""
import argparse
import base64
import importlib.util
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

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
import verify  # noqa: E402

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


def _decode(raw: bytes):
    """BGR image, or None when the upload is empty or not an image (cv2.imdecode raises on an empty buffer)."""
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None


def _pad_label(p: float, threshold: float) -> str:
    """Fails closed: only a score that is really below the threshold is live, so a NaN score is an attack."""
    return "live" if p < threshold else "spoof"


def _bad_threshold(threshold: float, match_threshold: Optional[float] = None) -> Optional[str]:
    if not 0.0 <= threshold <= 1.0:
        return "threshold must be a number in [0, 1]"
    if match_threshold is not None and not -1.0 <= match_threshold < float("inf"):
        return "match_threshold must be a finite number, at least -1"  # above 1 is allowed: it refuses everyone
    return None


def _facenet_installed() -> bool:
    return importlib.util.find_spec("facenet_pytorch") is not None


class NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-store, max-age=0"
        return resp


def create_app(
    model,
    dev,
    ckpt_name=None,
    warmup=True,
    embedder="auto",
    gallery_dir=None,
    match_threshold=verify.DEFAULT_MATCH_THRESHOLD,
):
    """Build the FastAPI app.

    embedder: "auto" loads facenet-pytorch InceptionResnetV1 lazily on the first verification
    request; None disables verification; any object with `.embed(face_bgr) -> (512,)` is used as is
    (tests pass a fake). gallery_dir: None keeps templates in memory only.
    """
    app = FastAPI(title="LiveCheck Face Anti-Spoofing Demo")
    if embedder == "auto":
        emb_holder = verify.LazyEmbedder(lambda: verify.try_load_embedder("cpu"))
    elif embedder is None:
        emb_holder = verify.LazyEmbedder(lambda: (None, "verification disabled (--no-verify)"))
    else:
        emb_holder = verify.LazyEmbedder(lambda: (embedder, "ok"))
    gallery = verify.Gallery(Path(gallery_dir) if gallery_dir else None)
    default_match_thr = float(match_threshold)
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
        if _bad_threshold(threshold):
            return JSONResponse({"error": _bad_threshold(threshold)}, status_code=400)
        img = _decode(await image.read())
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
        if not np.isfinite(p):
            return JSONResponse({"error": "the model returned a non-finite score"}, status_code=500)
        ok, buf = cv2.imencode(".jpg", cv2.resize(face, (224, 224)), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return {
            "found": True,
            "model_id": chosen_id,
            "spoof_prob": round(float(p), 4),
            "threshold": threshold,
            "label": _pad_label(p, threshold),
            "box": [int(v) for v in tight_box],
            "crop_box": [int(v) for v in crop_box],
            "size": [w, h],
            "face_jpeg_b64": base64.b64encode(buf.tobytes()).decode(),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    # ------------------------------------------------------------------
    # Enrollment / verification / identification behind the PAD gate
    # ------------------------------------------------------------------
    async def _pad_stage(image: UploadFile, threshold: float, cropped: str, model_id: str):
        """Decode, detect, PAD-score. Returns (ctx dict, error JSONResponse or None)."""
        t0 = time.perf_counter()
        if _bad_threshold(threshold):
            return None, JSONResponse({"error": _bad_threshold(threshold)}, status_code=400)
        img = _decode(await image.read())
        if img is None:
            return None, JSONResponse({"error": "cannot decode image"}, status_code=400)
        h, w = img.shape[:2]
        if cropped == "1":
            face, tight_box = img, (0, 0, w, h)
        else:
            face, _crop_box, tight_box = infer.crop_with_face_box(img, det)
            if face is None:
                return None, JSONResponse(
                    {"found": False, "decision": "reject", "reason": "no_face", "size": [w, h]}, status_code=200
                )
        chosen_id = model_id if model_id in loaded_models else "fsl_paper"
        net, kind = loaded_models[chosen_id]
        p = float(_score_face(net, kind, face, str(dev)))
        if not np.isfinite(p):
            return None, JSONResponse({"error": "the model returned a non-finite score"}, status_code=500)
        ok, buf = cv2.imencode(".jpg", cv2.resize(face, (160, 160)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        ctx = {
            "img": img,
            "tight_box": tight_box,
            "pad": {
                "model_id": chosen_id,
                "spoof_prob": round(p, 4),
                "threshold": float(threshold),
                "label": _pad_label(p, threshold),
            },
            "face_jpeg_b64": base64.b64encode(buf.tobytes()).decode() if ok else None,
            "pad_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        return ctx, None

    def _embed(ctx):
        emb, status = emb_holder.get()
        if emb is None:
            return None, status, 0.0
        t0 = time.perf_counter()
        vec = emb.embed(verify.face_for_embedding(ctx["img"], ctx["tight_box"]))
        return vec, "ok", round((time.perf_counter() - t0) * 1000, 1)

    def _disabled(status):
        return JSONResponse({"enabled": False, "error": status}, status_code=503)

    def _log(kind, payload):
        row = {
            "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "op": kind,
            "template_bytes": gallery.template_bytes(),
            "gallery_size": len(gallery),
            **{k: payload.get(k) for k in ("decision", "reason", "claimed", "identity", "cosine", "comparisons", "match_us", "us_per_comparison")},
            "spoof_prob": payload.get("pad", {}).get("spoof_prob"),
        }
        print("[verify] " + " ".join(f"{k}={v}" for k, v in row.items() if v is not None), flush=True)
        gallery.append_log(row)

    def _availability():
        if emb_holder.loaded:
            return emb_holder.embedder is not None, emb_holder.status
        if embedder is None:
            return False, "verification disabled (--no-verify)"
        if embedder == "auto":
            if not _facenet_installed():
                return False, "facenet-pytorch is not installed (pip install --no-deps facenet-pytorch)"
            return True, "facenet-pytorch found; vggface2 weights load on first use"
        return True, "ok"

    @app.get("/api/gallery")
    def gallery_info():
        enabled, status = _availability()
        return {
            "enabled": enabled,
            "status": status,
            "embedder": getattr(emb_holder.embedder, "name", "InceptionResnetV1 (facenet-pytorch, vggface2)"),
            "match_threshold": default_match_thr,
            "threshold_source": verify.THRESHOLD_SOURCE,
            "template_bytes": gallery.template_bytes(),
            "persisted": gallery.persist_dir is not None,
            "entries": gallery.entries(),
        }

    @app.post("/api/enroll")
    async def enroll(
        image: UploadFile = File(...),
        name: str = Form(...),
        threshold: float = Form(DEFAULT_THR),
        cropped: str = Form("0"),
        model_id: str = Form("fsl_paper"),
    ):
        try:
            name = verify.clean_name(name)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        ctx, err = await _pad_stage(image, threshold, cropped, model_id)
        if err is not None:
            return err
        out = {"op": "enroll", "claimed": name, "pad": ctx["pad"], "pad_ms": ctx["pad_ms"], "face_jpeg_b64": ctx["face_jpeg_b64"]}
        if ctx["pad"]["label"] == "spoof":
            out.update({"decision": "reject", "reason": "pad_attack", "enrolled": False})
            _log("enroll", out)
            return out
        vec, status, embed_ms = _embed(ctx)
        if vec is None:
            return _disabled(status)
        info = gallery.enroll(name, vec)
        out.update({"decision": "enrolled", "reason": "ok", "enrolled": True, "embed_ms": embed_ms, **info})
        _log("enroll", out)
        return out

    @app.post("/api/verify")
    async def verify_endpoint(
        image: UploadFile = File(...),
        name: str = Form(...),
        threshold: float = Form(DEFAULT_THR),
        match_threshold: Optional[float] = Form(None),
        cropped: str = Form("0"),
        model_id: str = Form("fsl_paper"),
    ):
        if _bad_threshold(threshold, match_threshold):
            return JSONResponse({"error": _bad_threshold(threshold, match_threshold)}, status_code=400)
        mthr = default_match_thr if match_threshold is None else float(match_threshold)
        tmpl = gallery.template(name)
        if tmpl is None:
            return JSONResponse({"error": f"'{name}' is not enrolled"}, status_code=404)
        ctx, err = await _pad_stage(image, threshold, cropped, model_id)
        if err is not None:
            return err
        out = {"op": "verify", "claimed": name, "pad": ctx["pad"], "pad_ms": ctx["pad_ms"], "face_jpeg_b64": ctx["face_jpeg_b64"],
               "template_bytes": gallery.template_bytes()}
        if ctx["pad"]["label"] == "spoof":
            out.update({"decision": "reject", "reason": "pad_attack", "match_threshold": mthr})
            _log("verify", out)
            return out
        vec, status, embed_ms = _embed(ctx)
        if vec is None:
            return _disabled(status)
        res = verify.verify_1to1(vec, tmpl, mthr)
        out.update(res)
        out.update({"embed_ms": embed_ms, "decision": "accept" if res["accept"] else "reject",
                    "reason": "match" if res["accept"] else "below_match_threshold"})
        _log("verify", out)
        return out

    @app.post("/api/identify")
    async def identify(
        image: UploadFile = File(...),
        threshold: float = Form(DEFAULT_THR),
        match_threshold: Optional[float] = Form(None),
        cropped: str = Form("0"),
        model_id: str = Form("fsl_paper"),
        top_k: int = Form(5),
    ):
        if _bad_threshold(threshold, match_threshold):
            return JSONResponse({"error": _bad_threshold(threshold, match_threshold)}, status_code=400)
        mthr = default_match_thr if match_threshold is None else float(match_threshold)
        ctx, err = await _pad_stage(image, threshold, cropped, model_id)
        if err is not None:
            return err
        out = {"op": "identify", "pad": ctx["pad"], "pad_ms": ctx["pad_ms"], "face_jpeg_b64": ctx["face_jpeg_b64"],
               "template_bytes": gallery.template_bytes()}
        if ctx["pad"]["label"] == "spoof":
            out.update({"decision": "reject", "reason": "pad_attack", "match_threshold": mthr})
            _log("identify", out)
            return out
        vec, status, embed_ms = _embed(ctx)
        if vec is None:
            return _disabled(status)
        names, mat = gallery.matrix()
        res = verify.identify_1toN(vec, names, mat, mthr, top_k=top_k)
        out.update(res)
        out.update({"embed_ms": embed_ms, "decision": "accept" if res["accept"] else "reject",
                    "reason": "match" if res["accept"] else ("empty_gallery" if not names else "unknown_identity")})
        _log("identify", out)
        return out

    @app.delete("/api/gallery/{name}")
    def gallery_remove(name: str):
        if not gallery.remove(name):
            return JSONResponse({"error": "not found"}, status_code=404)
        return {"removed": name, "entries": gallery.entries()}

    @app.post("/api/gallery/clear")
    def gallery_clear():
        gallery.clear()
        return {"entries": []}

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--no-warmup", action="store_true", help="skip the startup warmup pass")
    ap.add_argument("--no-verify", action="store_true", help="disable the enroll/verify/identify stage")
    ap.add_argument("--match-threshold", type=float, default=verify.DEFAULT_MATCH_THRESHOLD,
                    help="cosine similarity threshold for 1:1 / 1:N (default 0.70, see verify.py)")
    ap.add_argument("--persist-gallery", action="store_true",
                    help="also save templates to seminar2/results/.demo_gallery/ (self-gitignored)")
    a = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    ckpt_name = os.path.basename(a.ckpt) if a.ckpt else None
    app = create_app(
        infer.load(a.repo, a.ckpt, dev), dev, ckpt_name=ckpt_name, warmup=not a.no_warmup,
        embedder=None if a.no_verify else "auto",
        gallery_dir=verify.DEFAULT_GALLERY_DIR if a.persist_gallery else None,
        match_threshold=a.match_threshold,
    )
    print(f"LiveCheck ready on http://{a.host}:{a.port} (device={dev}, detector={INFO['detector']}, ckpt={INFO['checkpoint']})", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
