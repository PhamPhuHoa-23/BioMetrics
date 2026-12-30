"""Record the terminal and demo scenes of the Q5 video on one Kaggle T4 kernel (scene list: ../script.md).

How it works
  * a web terminal (ttyd) runs `tmux new-session -A -s rec bash`, so the shell survives page navigation;
  * headless Chromium (Playwright, 1920x1080) types every command into that terminal, as a person would;
  * frames come from the Chrome DevTools screencast (JPEG q90, sharper than Playwright's own video), each with
    its wall-clock time; at the end ffmpeg turns them into one real-time mp4 (rec/video.mp4);
  * bash's PROMPT_COMMAND appends "<exit code> <time>" to a marker file, which tells when a command has ended;
  * rec/timeline.json lists, per command: scene, text, typing start, Enter, end, exit code, and the last lines on
    screen, so the video can be cut, sped up and narrated locally (assemble.sh) with the real numbers.
Static slides (report figures and tables) are not recorded here; they are added at assembly.

Built by build_video_kernel.py --task record, which prepends NUAA_ID, kernel_common.py, SAMPLES (samples.json text)
and, for a draft made before the lane is committed, LANE ({repo path: text}).
"""
import base64
import shlex
import threading
import traceback

REC = f"{W}/rec"  # noqa: F821
FR = f"{T}/frames"  # noqa: F821
MARK = f"{T}/marker"  # noqa: F821
RC = f"{T}/bashrc"  # noqa: F821
TMUX_CONF = f"{T}/tmux.conf"  # noqa: F821
TTYD_PORT = 7681
DEMO_PORT = 8000
DEADLINE_H = 9.0
SMOKE = globals().get("SMOKE", False)  # CPU dry run: setup, S0, S2 without pytest, demo, Q2; no training
TL = {"events": [], "scenes": [], "notes": [], "smoke": SMOKE}
T_KERNEL = time.time()  # noqa: F821
os.makedirs(REC, exist_ok=True)  # noqa: F821
os.makedirs(FR, exist_ok=True)  # noqa: F821


def note(msg):
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - T_KERNEL) / 60:.1f}m] {msg}"  # noqa: F821
    print(line, flush=True)
    TL["notes"].append(line)


def save_tl():
    json.dump(TL, open(f"{REC}/timeline.json", "w"), indent=1, ensure_ascii=False)  # noqa: F821


# ---------------------------------------------------------------- off-camera setup
def install_tools():
    sh("apt-get -qq update >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get -qq install -y "  # noqa: F821
       "tmux ffmpeg fonts-dejavu-core fonts-noto-core >/dev/null 2>&1", check=False)
    sh(f"wget -q -O {T}/ttyd https://github.com/tsl0922/ttyd/releases/download/1.7.7/ttyd.x86_64 && chmod +x {T}/ttyd")  # noqa: F821
    sh(f"{sys.executable} -m pip install -q playwright")  # noqa: F821
    sh(f"{sys.executable} -m playwright install --with-deps chromium >/dev/null 2>&1")  # noqa: F821
    missing = [b for b in ("tmux", "ffmpeg") if not shutil.which(b)]  # noqa: F821
    if missing:
        sys.exit(f"apt-get did not install {missing}")  # noqa: F821
    TL["tools"] = sh("tmux -V; ffmpeg -version | head -1; " + f"{T}/ttyd --version", check=False).strip().splitlines()  # noqa: F821


def write_shell(env):
    exports = "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env.items())
    open(RC, "w").write(f"""
{exports}
export PATH={shlex.quote(os.path.dirname(sys.executable))}:$PATH
export PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export WANDB_MODE=offline WANDB_SILENT=true TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONHASHSEED=2022 MPLBACKEND=Agg
export HISTFILE=/dev/null TERM=xterm-256color
PS1='\\[\\e[1;32m\\]kaggle-t4\\[\\e[0m\\]:\\[\\e[1;34m\\]\\W\\[\\e[0m\\]$ '
PROMPT_COMMAND='echo "$? $(date +%s.%N)" >> {MARK}'
cd {T}
""")  # noqa: F821
    open(TMUX_CONF, "w").write("set -g status off\nset -g mouse off\nset -g escape-time 0\n"
                               "set -g history-limit 100000\nset -g default-terminal xterm-256color\n")


def start_ttyd():
    cmd = [f"{T}/ttyd", "-p", str(TTYD_PORT), "-W",  # noqa: F821
           "-t", "fontSize=21", "-t", "fontFamily=DejaVu Sans Mono", "-t", "rendererType=dom",
           "-t", "disableLeaveAlert=true", "-t", "disableResizeOverlay=true", "-t", "cursorBlink=false",
           "-t", 'theme={"background":"#1d1f21","foreground":"#e0e0e0"}',
           "tmux", "-f", TMUX_CONF, "new-session", "-A", "-s", "rec", f"bash --rcfile {RC}"]
    return subprocess.Popen(cmd, stdout=open(f"{T}/ttyd.log", "w"), stderr=subprocess.STDOUT)  # noqa: F821


# ---------------------------------------------------------------- recorder
class Recorder:
    """Chrome DevTools screencast -> JPEG files with wall-clock times. Frames arrive only when the screen changes."""

    def __init__(self, page):
        self.page, self.n, self.last, self.min_dt = page, 0, 0.0, 0.1
        self.index = open(f"{FR}/index.txt", "w")
        self.cdp = page.context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self._frame)
        self.on = False

    def start(self):
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 90, "maxWidth": 1920,
                                               "maxHeight": 1080, "everyNthFrame": 1})
        self.on = True

    def stop(self):
        if self.on:
            self.cdp.send("Page.stopScreencast")
            self.on = False

    def _frame(self, p):
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": p["sessionId"]})
        except Exception:  # noqa: BLE001
            pass
        t = time.time()  # noqa: F821
        if t - self.last < self.min_dt:
            return
        self.last = t
        fn = f"{FR}/{self.n:07d}.jpg"
        open(fn, "wb").write(base64.b64decode(p["data"]))
        self.index.write(f"{fn} {t:.3f}\n")
        self.index.flush()
        self.n += 1

    def snap(self):
        """Force one frame now (a static page sends none)."""
        t = time.time()  # noqa: F821
        fn = f"{FR}/{self.n:07d}.jpg"
        self.page.screenshot(path=fn, type="jpeg", quality=90)
        self.index.write(f"{fn} {t:.3f}\n")
        self.index.flush()
        self.n += 1
        self.last = t


def encode(path_out):
    rows = [l.split() for l in open(f"{FR}/index.txt") if l.strip()]
    if not rows:
        return None
    rows.append([rows[-1][0], f"{time.time():.3f}"])  # noqa: F821
    with open(f"{FR}/concat.txt", "w") as f:
        for (fn, t), (_, t2) in zip(rows, rows[1:]):
            f.write(f"file '{fn}'\nduration {max(float(t2) - float(t), 0.001):.3f}\n")
        f.write(f"file '{rows[-1][0]}'\n")
    sh(f"ffmpeg -y -loglevel error -f concat -safe 0 -i {FR}/concat.txt -vf 'scale=1920:1080,fps=25' "  # noqa: F821
       f"-c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p {path_out}")
    return float(rows[0][1])


# ---------------------------------------------------------------- terminal driving
def marks():
    try:
        return [l.split() for l in open(MARK) if l.strip()]
    except OSError:
        return []


def screen_tail(n=60):
    return sh(f"tmux capture-pane -p -t rec -S -{n}", check=False).rstrip().splitlines()[-n:]  # noqa: F821


class Shell:
    def __init__(self, page, rec):
        self.page, self.rec, self.scene = page, rec, None

    def open(self):
        self.page.goto(f"http://127.0.0.1:{TTYD_PORT}/", wait_until="load")
        self.page.wait_for_selector(".xterm-screen", timeout=60000)
        self.page.wait_for_timeout(1500)
        self.page.click(".xterm-screen")
        self.rec.snap()

    def wait_prompt(self, n0, timeout):
        t0 = time.time()  # noqa: F821
        while time.time() - t0 < timeout:  # noqa: F821
            if len(marks()) > n0:
                return marks()[-1]
            self.page.wait_for_timeout(400)  # pumps screencast events, unlike time.sleep
        return None

    def clear(self):
        n0 = len(marks())
        sh("tmux clear-history -t rec", check=False)  # noqa: F821
        self.page.keyboard.type("clear", delay=0)
        self.page.keyboard.press("Enter")
        self.wait_prompt(n0, 20)
        self.page.wait_for_timeout(600)
        TL["events"].append({"scene": self.scene, "kind": "clear", "t_end": time.time()})  # noqa: F821

    def run(self, cmd, label="", timeout=600, long=False, hold=2.0, delay=38):
        n0 = len(marks())
        ev = {"scene": self.scene, "label": label, "cmd": cmd, "long": long, "t_type": time.time()}  # noqa: F821
        self.page.keyboard.type(cmd, delay=delay)
        self.page.wait_for_timeout(400)
        ev["t_enter"] = time.time()  # noqa: F821
        self.page.keyboard.press("Enter")
        if long:
            self.rec.min_dt = 0.5
        m = self.wait_prompt(n0, timeout)
        self.rec.min_dt = 0.1
        if m is None:
            note(f"TIMEOUT after {timeout}s: {cmd[:80]}")
            self.page.keyboard.press("Control+C")
            m = self.wait_prompt(n0, 30) or ["timeout", str(time.time())]  # noqa: F821
            ev["timed_out"] = True
        ev["rc"], ev["t_done"] = m[0], float(m[1])
        ev["minutes"] = round((ev["t_done"] - ev["t_enter"]) / 60, 2)
        self.rec.snap()  # same reason as in demo_steps: the last lines of output may be in a dropped frame
        self.page.wait_for_timeout(int(hold * 1000))
        ev["t_end"] = time.time()  # noqa: F821
        ev["screen"] = screen_tail()
        TL["events"].append(ev)
        save_tl()
        note(f"[{self.scene}] rc={ev['rc']} {ev['minutes']}m  {cmd[:90]}")
        return ev


def scene(name, shell):
    shell.scene = name
    TL["scenes"].append({"scene": name, "t_start": time.time()})  # noqa: F821
    save_tl()


def scene_end():
    TL["scenes"][-1]["t_end"] = time.time()  # noqa: F821
    save_tl()


# ---------------------------------------------------------------- demo page
def demo_steps(page, rec, nuaa):
    S = json.loads(SAMPLES)  # noqa: F821
    live = lambda rel: f"{nuaa}/ClientFace/{rel}"  # noqa: E731
    out = []

    def step(label, mode, name, rel):
        ev = {"scene": "S5", "label": label, "mode": mode, "name": name, "file": rel, "t_start": time.time()}  # noqa: F821
        page.click(f'[data-vf="{mode}"]')
        page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
        page.set_input_files("#file", live(rel))
        page.wait_for_timeout(3000)  # the page runs PAD on upload; show image and verdict
        page.locator("#verify-card").scroll_into_view_if_needed()
        page.wait_for_timeout(800)
        if name:
            page.fill("#vf-name", "")
            page.click("#vf-name")
            page.keyboard.type(name, delay=70)
        page.wait_for_timeout(500)
        ev["t_click"] = time.time()  # noqa: F821
        page.click("#vf-run")
        page.wait_for_timeout(300)
        page.wait_for_function("!document.getElementById('vf-run').disabled", timeout=120000)
        page.wait_for_selector("#vf-result:not([hidden])", timeout=60000)
        page.wait_for_timeout(400)
        rec.snap()  # _frame drops a frame that comes within min_dt of the last one, which can be the one with the result
        ev["snap"] = True
        page.wait_for_timeout(4100)
        ev["result"] = page.inner_text("#vf-result")
        ev["gallery"] = page.inner_text("#vf-list")
        ev["t_end"] = time.time()  # noqa: F821
        out.append(ev)
        TL["events"].append(ev)
        save_tl()
        note(f"[S5] {label}: {ev['result'][:120]!r}")

    rec.snap()
    for p, rels in S["enrolled"].items():
        for rel in rels:
            step(f"enroll nguoi_{p}", "enroll", f"nguoi_{p}", rel)
    sel = S["selected"]
    step("genuine", "verify", sel["genuine_accept"]["name"], sel["genuine_accept"]["file"])
    step("impostor", "verify", sel["impostor_reject"]["name"], sel["impostor_reject"]["file"])
    step(f"error ({sel['error']['kind']})", "verify", sel["error"]["name"], sel["error"]["file"])
    step("identify", "identify", None, sel["genuine_accept"]["file"])
    page.screenshot(path=f"{REC}/demo_last.png")
    return out


def scenes_train(sh_):
    # S3a: NUAA, the authors' own training command -------------------------
    sh_.clear()
    scene("S3a", sh_)
    sh_.run("python seminar2/data/prepare_nuaa.py --src $NUAA --root $DATA", "prepare_nuaa", 1800, long=True, hold=3)
    sh_.run("python seminar2/lanes/quy/video/nuaa_config.py --repo docs/UniDefense --data $DATA --seed 2022",
            "nuaa_config", 600, hold=5)
    sh_.run("cd docs/UniDefense", "cd", hold=0.5)
    sh_.run("torchrun --nproc_per_node=1 --master_port 10020 main.py --config config/ocim/model_nuaa.yml "
            "--engine OCIM --offline", "nuaa_train", 3 * 3600, long=True, hold=4, delay=25)
    sh_.run("cd ../..", "cd", hold=0.5)
    scene_end()

    # S3b: E1 SynthASpoof, lane Minh's command -----------------------------
    sh_.clear()
    scene("S3b", sh_)
    sh_.run("ls -la $ZIP && python -c \"import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); "
            "print(sum(n.endswith('.png') for n in z.namelist()), 'PNG')\" $ZIP", "zip check", 600, hold=3, delay=20)
    sh_.run("python seminar2/train_synthaspoof.py --model fsl_official --seed 2022 --split-seed 2022 --zip $ZIP "
            "--steps 4000 --pretrained docs/UniDefense/ckpt/resnet18-5c106cde.pth --unidefense-repo docs/UniDefense "
            "--out-dir runs/e1_fsl_official_s2022 --workers 4 "
            "--boxes seminar2/lanes/minh/data/synthaspoof_mtcnn_boxes.json.gz --require-boxes "
            "--expected-box-keys 103797 --crossdata-root /kaggle/input --nuaa-dir $NUAA",
            "e1_train", int(2.5 * 3600), long=True, hold=4, delay=15)
    scene_end()


def scenes_results(sh_):
    # S4: results ----------------------------------------------------------
    sh_.clear()
    scene("S4", sh_)
    sh_.run("python seminar2/lanes/quy/video/show_results.py --nuaa docs/UniDefense/runs/FSL/NUAA_s2022/records.txt "
            "--e1 runs/e1_fsl_official_s2022/results.json", "show_results", 300, hold=8, delay=20)
    sh_.clear()
    sh_.run("python seminar2/repro/recompute_from_release.py --out tmp/recompute", "recompute", 900, hold=5)
    sh_.run("ls tmp/recompute runs/e1_fsl_official_s2022/plots", "plots", hold=4)
    scene_end()


# ---------------------------------------------------------------- the scenes
def main():
    note("setup (off camera)")
    install_tools()
    from playwright.sync_api import sync_playwright
    nuaa = fetch_nuaa()  # noqa: F821  (off camera: the download link must not appear)
    zips = glob.glob("/kaggle/input/**/SynthASpoof.zip", recursive=True)  # noqa: F821
    TL["synthaspoof_zip"] = zips[:1]
    env = {"BUNDLE": find_input("biometrics.bundle"), "NUAA": nuaa, "DATA": f"{T}/nuaa_ocim",  # noqa: F821
           "ZIP": zips[0] if zips else "MISSING"}
    TL["env"] = env
    write_shell(env)
    ttyd = start_ttyd()
    time.sleep(2)  # noqa: F821
    save_tl()

    with sync_playwright() as pw:
        br = pw.chromium.launch(args=["--disable-gpu", "--font-render-hinting=none"])
        ctx = br.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1, locale="vi-VN")
        page = ctx.new_page()
        rec = Recorder(page)
        sh_ = Shell(page, rec)
        sh_.open()
        rec.start()
        TL["video_t0_hint"] = time.time()  # noqa: F821
        try:
            # S0: commit -------------------------------------------------------
            scene("S0", sh_)
            sh_.page.wait_for_timeout(1500)
            sh_.run("git clone -q $BUNDLE BioMetrics && cd BioMetrics", "clone", 300)
            sh_.run("git log -1 --format='%h  %ad  %s' --date=short", "commit", hold=4)
            scene_end()
            place_demo_ckpt()  # noqa: F821  (off camera: copy of the release checkpoint, SHA-256 checked)
            if "LANE" in globals():  # draft only: lane files not yet committed
                for rel, text in LANE.items():  # noqa: F821
                    dst = f"{REPO}/{rel}"  # noqa: F821
                    os.makedirs(os.path.dirname(dst), exist_ok=True)  # noqa: F821
                    open(dst, "w", encoding="utf-8").write(text)
                TL["lane_injected"] = sorted(LANE)  # noqa: F821

            # S2: environment and install -------------------------------------
            sh_.clear()
            scene("S2", sh_)
            sh_.run("nvidia-smi -L ; lscpu | grep 'Model name' ; free -h | head -2 ; python --version", "machine", hold=4)
            sh_.run("git submodule update --init docs/UniDefense", "submodule", 300)
            sh_.run("git -C docs/UniDefense log -1 --format='%h %ad' --date=short", "upstream commit", hold=3)
            sh_.run("python3 seminar2/patches/apply_compat.py docs/UniDefense", "compat patches", hold=4)
            sh_.run("pip install -q -r requirements.txt", "pip", 1800, long=True)
            sh_.run("pip install -q --no-deps facenet-pytorch", "facenet", 600)
            if not SMOKE:
                sh_.run("python -m pytest -p no:cacheprovider -q seminar2/data/test_synthaspoof.py seminar2/eval/test_metrics.py "
                        "seminar2/models/test_fsl_core.py seminar2/test_train_synthaspoof.py", "pytest", 1800, long=True,
                        hold=4, delay=20)
            else:
                sh_.run("for i in $(seq 1 8); do echo step $i; sleep 2; done", "long smoke", 120, long=True)
            scene_end()

            if not SMOKE:
                scenes_train(sh_)
                scenes_results(sh_)

            # S5: demo ----------------------------------------------------------
            sh_.clear()
            scene("S5", sh_)
            if SMOKE:
                sh_.run("ls -la seminar2/results/.demo_cache", "demo cache", hold=1)
            else:
                sh_.run("python seminar2/demo/run_demo.py --check", "demo check", 900, hold=4)
            scene_end()
            rec.stop()
            srv, _ = start_demo("auto", DEMO_PORT)  # noqa: F821  (off camera, then only the page is shown)
            page.goto(f"http://127.0.0.1:{DEMO_PORT}/", wait_until="load")
            page.wait_for_function("document.getElementById('vf-state') && "
                                   "!/Đang kiểm tra/.test(document.getElementById('vf-state').textContent)",
                                   timeout=120000)
            page.wait_for_timeout(2500)
            rec.start()
            scene("S5web", sh_)
            demo_steps(page, rec, nuaa)
            scene_end()
            srv.terminate()

            # S6: extensions ----------------------------------------------------
            rec.stop()
            sh_.open()
            rec.start()
            sh_.clear()
            scene("S6", sh_)
            sh_.run("python seminar2/lanes/quy/check_nuaa_overlap.py --src $NUAA --out tmp/q1.json | tail -32",
                    "q1", 900, hold=6)
            sh_.clear()
            sh_.run("python seminar2/lanes/quy/dfm_coverage.py --out-dir tmp/q2", "q2", 600, hold=6)
            sh_.clear()
            sh_.run("sed -n '44,51p' seminar2/lanes/quy/RESULT.md", "q3 table", hold=8)
            scene_end()
        except Exception:  # noqa: BLE001
            TL["error"] = traceback.format_exc()
            note("ERROR\n" + TL["error"])
            try:
                page.screenshot(path=f"{REC}/error.png")
            except Exception:  # noqa: BLE001
                pass
        finally:
            try:
                rec.stop()
            except Exception:  # noqa: BLE001
                pass
            rec.index.close()
            br.close()
            ttyd.terminate()
    collect()


def collect():
    note("encoding")
    TL["video_t0"] = encode(f"{REC}/video.mp4")
    TL["frames"] = sum(1 for _ in open(f"{FR}/index.txt"))
    os.makedirs(f"{REC}/files", exist_ok=True)  # noqa: F821
    for pat in ["tmp/recompute/*.png", "tmp/recompute/plots/*.png", "tmp/recompute/*.json", "runs/e1_fsl_official_s2022/plots/*.png",
                "runs/e1_fsl_official_s2022/results.json", "docs/UniDefense/runs/FSL/NUAA_s2022/records.txt",
                "tmp/q1.json", "tmp/q2/*"]:
        for f in glob.glob(f"{REPO}/{pat}"):  # noqa: F821
            dst = f"{REC}/files/{os.path.relpath(f, REPO)}"  # noqa: F821
            os.makedirs(os.path.dirname(dst), exist_ok=True)  # noqa: F821
            shutil.copy(f, dst)  # noqa: F821
    TL["kernel_minutes"] = round((time.time() - T_KERNEL) / 60, 1)  # noqa: F821
    save_tl()
    json.dump(LOG, open(f"{REC}/setup_log.json", "w"), indent=1)  # noqa: F821
    note(f"done: {TL['frames']} frames, video_t0={TL['video_t0']}")


def deadline():
    note("DEADLINE reached: encoding what was recorded")
    TL["deadline_fired"] = True
    try:
        collect()
    finally:
        os._exit(0)  # noqa: F821


wd = threading.Timer(DEADLINE_H * 3600, deadline)
wd.daemon = True
wd.start()
main()
