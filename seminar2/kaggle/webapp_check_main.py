"""End-to-end check of the Gradio web demo (Kaggle CPU kernel body).

Starts seminar2/demo/app.py exactly as a user would, then drives it through its
HTTP API with gradio_client: 10 live + 10 spoof NUAA test faces with the
'already cropped' option, plus 6 images through the face-detection path.
Each app answer is compared with a direct call to infer.spoof_prob.
"""
import glob, json, os, subprocess, sys, time
W = "/kaggle/working"; REPO = "/kaggle/tmp/UniDefense"
os.makedirs("/kaggle/tmp", exist_ok=True)
for n, b in BUNDLE.items():  # noqa: F821
    open(f"/kaggle/tmp/{n}", "w").write(b)
def sh(c): p = subprocess.run(c, shell=True, capture_output=True, text=True); return p.returncode, p.stdout + p.stderr
R = {}
R["pip"] = sh("pip install -q timm==0.9.16 gdown 'gradio>=4.0' gradio_client 2>&1 | tail -2")
sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {REPO} && cd {REPO} && git checkout -q 6213c4e")
sh(f"cd /kaggle/tmp && python -c \"import gdown; gdown.download(id='{NUAA_ID}', output='d.zip', quiet=True)\" && unzip -q -o d.zip")  # noqa: F821
src = os.path.dirname(glob.glob("/kaggle/tmp/**/client_test_face.txt", recursive=True)[0])
ck = glob.glob("/kaggle/input/**/fsl_nuaa_best_s2022.bin", recursive=True)[0]
log = open(f"{W}/app.log", "w")
app = subprocess.Popen([sys.executable, "/kaggle/tmp/app.py", "--repo", REPO, "--ckpt", ck, "--port", "7860"], stdout=log, stderr=subprocess.STDOUT)
from gradio_client import Client, handle_file  # noqa: E402
client = None
for _ in range(120):
    try:
        client = Client("http://127.0.0.1:7860/", verbose=False); break
    except Exception:
        time.sleep(5)
R["app_started"] = client is not None
if client is None:
    app.kill(); json.dump(R, open(f"{W}/webapp_check.json", "w"), indent=1); sys.exit(1)
R["api"] = str(client.view_api(return_format="dict", print_info=False).get("named_endpoints", {}).keys())
sys.path.insert(0, "/kaggle/tmp")
import cv2, torch  # noqa: E402
import infer  # noqa: E402
model = infer.load(REPO, ck, "cpu")
def pick(name, sub, k):
    rows = [l.split()[0].replace("\\", "/") for l in open(f"{src}/{name}_test_face.txt", encoding="latin-1") if l.strip()]
    return [f"{src}/{sub}/{r}" for r in rows[:: max(1, len(rows) // k)][:k]]
cases = [(p, 0) for p in pick("client", "ClientFace", 10)] + [(p, 1) for p in pick("imposter", "ImposterFace", 10)]
rows = []
for path, lab in cases:
    face, text, probs = client.predict(handle_file(path), 0.057, True, api_name="/predict")
    p_app = probs["confidences"][0]["confidence"] if probs["confidences"][0]["label"] == "SPOOF" else probs["confidences"][1]["confidence"]
    p_direct = infer.spoof_prob(model, cv2.imread(path), "cpu")
    rows.append({"img": os.path.basename(path), "label": lab, "p_app": round(p_app, 4), "p_direct": round(p_direct, 4),
                 "app_says_spoof": "SPOOF" in text})
R["cropped_cases"] = rows
R["max_abs_diff_app_vs_direct"] = max(abs(r["p_app"] - r["p_direct"]) for r in rows)
R["accuracy_at_0.057"] = sum(r["app_says_spoof"] == bool(r["label"]) for r in rows) / len(rows)
det = []
for path, lab in cases[:3] + cases[10:13]:
    face, text, probs = client.predict(handle_file(path), 0.057, False, api_name="/predict")
    det.append({"img": os.path.basename(path), "label": lab, "text": text.replace("\n", " ")[:120]})
R["detection_path"] = det
app.terminate()
json.dump(R, open(f"{W}/webapp_check.json", "w"), indent=1)
print(json.dumps(R, indent=1, ensure_ascii=False))
