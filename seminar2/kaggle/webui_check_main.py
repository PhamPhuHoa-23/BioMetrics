"""End-to-end check of the custom web demo (FastAPI + HTML/CSS/JS) on a Kaggle CPU kernel.

Starts seminar2/demo/web/server.py with the trained checkpoint, then:
  1. GET / and the static files (HTTP 200)
  2. GET /api/info
  3. POST /api/predict: 10 live + 10 spoof NUAA test faces (cropped=1), compared with a direct
     infer.spoof_prob call; and 6 images through the face-detection path (cropped=0)
  4. if Playwright can be installed: load the page in headless Chromium, upload a spoof and a live
     image, and save screenshots of the real UI with real model output
"""
import base64, glob, json, os, subprocess, sys, time
W = "/kaggle/working"; REPO = "/kaggle/tmp/UniDefense"; WEB = "/kaggle/tmp/web"
os.makedirs(f"{WEB}/static", exist_ok=True)
for n, b in BUNDLE.items():  # noqa: F821
    dst = f"{WEB}/{n.replace('web__', '').replace('__', '/')}" if n.startswith("web__") else f"/kaggle/tmp/{n}"
    os.makedirs(os.path.dirname(dst), exist_ok=True); open(dst, "w").write(b)
def sh(c): p = subprocess.run(c, shell=True, capture_output=True, text=True); return p.returncode, p.stdout + p.stderr
R = {}
R["pip"] = sh("pip install -q timm==0.9.16 gdown fastapi uvicorn python-multipart requests 2>&1 | tail -2; pip install -q facenet-pytorch --no-deps 2>&1 | tail -1")[0]
sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {REPO} && cd {REPO} && git checkout -q 6213c4e")
sh(f"cd /kaggle/tmp && python -c \"import gdown; gdown.download(id='{NUAA_ID}', output='d.zip', quiet=True)\" && unzip -q -o d.zip")  # noqa: F821
src = os.path.dirname(glob.glob("/kaggle/tmp/**/client_test_face.txt", recursive=True)[0])
ck = glob.glob("/kaggle/input/**/fsl_nuaa_best_s2022.bin", recursive=True)[0]
sh(f"cp /kaggle/tmp/infer.py {WEB}/../infer.py")  # server imports infer from its parent folder
log = open(f"{W}/server.log", "w")
srv = subprocess.Popen([sys.executable, f"{WEB}/server.py", "--repo", REPO, "--ckpt", ck, "--port", "8000"], stdout=log, stderr=subprocess.STDOUT)
import requests  # noqa: E402
U = "http://127.0.0.1:8000"
for _ in range(120):
    try:
        if requests.get(U + "/api/info", timeout=2).ok: break
    except Exception: time.sleep(3)
R["pages"] = {p: requests.get(U + p).status_code for p in ("/", "/static/style.css", "/static/app.js")}
R["info"] = requests.get(U + "/api/info").json()
sys.path.insert(0, "/kaggle/tmp")
import cv2  # noqa: E402
import infer  # noqa: E402
model = infer.load(REPO, ck, "cpu")
def pick(name, sub, k):
    rows = [l.split()[0].replace("\\", "/") for l in open(f"{src}/{name}_test_face.txt", encoding="latin-1") if l.strip()]
    return [f"{src}/{sub}/{r}" for r in rows[:: max(1, len(rows) // k)][:k]]
cases = [(p, 0) for p in pick("client", "ClientFace", 10)] + [(p, 1) for p in pick("imposter", "ImposterFace", 10)]
rows = []
for path, lab in cases:
    j = requests.post(U + "/api/predict", files={"image": open(path, "rb")}, data={"threshold": 0.057, "cropped": "1"}).json()
    rows.append({"img": os.path.basename(path), "label": lab, "p_api": j["spoof_prob"], "api_label": j["label"],
                 "p_direct": round(infer.spoof_prob(model, cv2.imread(path), "cpu"), 4), "ms": j["latency_ms"]})
R["cropped_cases"] = rows
R["max_abs_diff_api_vs_direct"] = max(abs(r["p_api"] - r["p_direct"]) for r in rows)
R["accuracy_at_0.057"] = sum((r["api_label"] == "spoof") == bool(r["label"]) for r in rows) / len(rows)
R["detection_path"] = [{k: v for k, v in requests.post(U + "/api/predict", files={"image": open(p, "rb")},
                        data={"threshold": 0.057, "cropped": "0"}).json().items() if k != "face_jpeg_b64"} for p, _ in cases[:3] + cases[10:13]]
rc, out = sh("pip install -q playwright 2>&1 | tail -1 && python -m playwright install --with-deps chromium 2>&1 | tail -2")
R["playwright_install"] = rc
if rc == 0:
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1280, "height": 900})
            pg.goto(U + "/"); pg.wait_for_timeout(1500)
            for tag, (path, lab) in (("spoof", cases[11]), ("live", cases[0])):
                pg.set_input_files("#file", path); pg.check("#cropped") if not pg.is_checked("#cropped") else None
                pg.wait_for_timeout(2500); pg.screenshot(path=f"{W}/ui_{tag}.png", full_page=True)
                R[f"ui_{tag}"] = {"verdict": pg.inner_text("#verdict-label"), "prob": pg.inner_text("#prob"), "status": pg.inner_text("#status-text")}
            b.close()
    except Exception as e:
        R["playwright_error"] = repr(e)[:300]
srv.terminate()
json.dump(R, open(f"{W}/webui_check.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in R.items() if k != "cropped_cases"}, indent=1, ensure_ascii=False))
