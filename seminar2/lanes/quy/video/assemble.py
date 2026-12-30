"""Cut, speed up and narrate the recorded session into the Q5 video (scene list: ../script.md).

  python assemble.py --rec <out_record>/rec --report ~/working_space/.work/biometrics/assets/report \
                     --tts ~/working_space/.work/biometrics/tts --out ~/working_space/.work/biometrics/video/q5.mp4

Rules (requirement 3 of the assignment: a sped-up part must say so on screen):
  * every command is kept from the first typed key to a short hold after it ends;
  * a command that waits longer than 25 s keeps its first and last seconds at real speed and plays the middle fast,
    with a badge "Đã tua nhanh X phút Y giây" (time removed from the real run) for the whole fast part;
  * the narration of a scene starts with the scene; when it is longer than the pictures, the scene's still images
    are held longer (or the last frame is frozen); when it is shorter, the pictures run on in silence;
  * `clear` and everything off camera between scenes is left out;
  * with the clips of --motion (silent, rendered by the Remotion project outside the repo, see ../RUN.md) S0 opens with a
    title card and shows the terminal in a window, S1 is an animated explainer, S7 an end card, and the results of S4 and
    the DFM coverage of S6 are animated charts with their own narration (the exported plot is shown beside its chart),
    S5 starts with an animation of the enrolment, and the six sections of the assignment are joined by a wipe with the name;
    without them the scenes use the recording, the exported plots and the report images as before.
Needs ffmpeg/ffprobe and Pillow (the Homebrew ffmpeg has no drawtext, so text is drawn as PNG).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
W, H, FPS = 1920, 1080, 25
ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS)]
TRAIN = {"nuaa_train": (20, 15, 8), "e1_train": (20, 15, 8)}  # head, tail, fast seconds
DEFAULT_FAST = (6, 6, 3)
MOTION = ("intro_title.mp4", "terminal_frame.png", "s1_explainer.mp4", "s1_voice.wav", "outro.mp4",
          "s4_charts.mp4", "s4_voice.wav", "s6_dfm.mp4", "s6_voice.wav",
          "s5_enroll.mp4", "s5a_voice.wav", "s5b_voice.wav", "wipe_1", "wipe_2", "wipe_3", "wipe_4", "wipe_5", "wipe_6")
WIPE, WIPE_CUT = 60, 32  # frames of a section change; from frame WIPE_CUT the next scene is underneath
FACES = ((444, 112, 588, 872), (1056, 236, 80, 80))  # x, y, w, h of the input panel and the thumbnail on the LiveCheck page
RECENT = (1046, 930, 76, 74)  # photo in the list "Gần đây"; the first enrolment result pushes it off the screen
TERM_CROP = (1200, 540)      # part of the recording shown in the S0 window (top left, where the text is)
TERM_BOX = (184, 228, 1552, 698)  # x, y, w, h on screen, inside HOLE of the Remotion TerminalFrame


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)
    if p.returncode:
        sys.exit(f"ffmpeg failed: {' '.join(cmd)[:300]}\n{p.stderr[-1500:]}")


def dur(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return float(p.stdout.strip())


def badge_png(text, path):
    f = ImageFont.truetype(FONT, 34)
    l, t, r, b = f.getbbox(text)
    im = Image.new("RGBA", (r - l + 48, b - t + 30), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, im.width - 1, im.height - 1], 14, fill=(200, 40, 40, 225))
    d.text((24 - l, 15 - t), text, font=f, fill=(255, 255, 255, 255))
    im.save(path)


def fast_text(seconds):
    m, s = divmod(int(round(seconds)), 60)
    return f"Đã tua nhanh {m} phút {s} giây" if m else f"Đã tua nhanh {s} giây"


class Builder:
    def __init__(self, a, tl):
        self.a, self.tl = a, tl
        self.t0 = tl["video_t0"]
        self.tmp = os.path.join(os.path.dirname(a.out), "parts")
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.makedirs(self.tmp)
        self.n = 0
        self.src = os.path.join(a.rec, "video.mp4")

    def name(self, ext="mp4"):
        self.n += 1
        return os.path.join(self.tmp, f"{self.n:04d}.{ext}")

    # -- pieces: silent 1920x1080 clips ------------------------------------------------------------
    def clip(self, a, b, speed=1.0, badge=None, web=False, recent=0):
        out = self.name()
        a, b = max(a - self.t0, 0), b - self.t0
        vf = f"setpts=(PTS-STARTPTS)/{speed},fps={FPS},scale={W}:{H}"
        if web and self.a.blur_faces:  # the scores, thresholds and decisions beside the photo stay readable
            for i, (x, y, w, h) in enumerate(FACES + ((RECENT,) if recent else ())):
                until = f":enable='lt(t,{recent / speed:.3f})'" if i == len(FACES) else ""
                vf += f",split[m{i}][c{i}];[c{i}]crop={w}:{h}:{x}:{y},gblur=sigma=22:steps=3[b{i}];[m{i}][b{i}]overlay={x}:{y}{until}"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", self.src]
        if badge:
            png = self.name("png")
            badge_png(badge, png)
            cmd += ["-i", png, "-filter_complex", f"[0:v]{vf}[v];[v][1:v]overlay=W-w-40:40[o]", "-map", "[o]"]
        else:
            cmd += ["-vf", vf]
        run(cmd + ["-an", *ENC, out])
        return {"file": out, "len": dur(out), "still": False}

    def video(self, path):
        """A ready-made silent clip, brought to the encoding and colour matrix of the other pieces."""
        out = self.name()
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vf",
             # through RGB: a direct YUV->YUV matrix change rounds the dark background to another shade
             f"scale={W}:{H},format=gbrp,scale=out_color_matrix=bt601:out_range=tv,format=yuv420p,"
             f"setparams=color_primaries=unknown:color_trc=unknown,fps={FPS}",
             "-an", *ENC, "-colorspace", "bt470bg", out])
        return {"file": out, "len": dur(out), "still": False}

    def edge(self, path, last):
        """First or last frame of a clip as PNG."""
        png = self.name("png")
        seek = ["-sseof", "-0.2"] if last else []
        run(["ffmpeg", "-y", "-loglevel", "error", *seek, "-i", path, *(["-update", "1"] if last else ["-frames:v", "1"]), png])
        return png

    def over(self, before, after, cut, frames, layer=None):
        """Still end of `before`, then still start of `after`: under the section wipe `layer` (folder of RGBA frames), or
        as a plain crossfade. Composed here frame by frame: ffmpeg's overlay kept showing the first still."""
        out = self.name()
        a, b = (Image.open(self.edge(*x)).convert("RGB") for x in ((before, True), (after, False)))
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                              "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt601:out_range=tv,format=yuv420p,"
                              "setparams=color_primaries=unknown:color_trc=unknown", "-an", *ENC, "-colorspace", "bt470bg", out],
                             stdin=subprocess.PIPE)
        for n in range(frames):
            if layer:
                im = (a if n < cut else b).copy()
                top = Image.open(os.path.join(layer, f"element-{n:02d}.png")).convert("RGBA")
                im.paste(top, (0, 0), top)
            else:
                im = Image.blend(a, b, n / (frames - 1))
            p.stdin.write(im.tobytes())
        p.stdin.close()
        if p.wait():
            sys.exit(f"ffmpeg failed on the transition {out}")
        return {"file": out, "len": dur(out), "still": False}

    def wipe(self, n, before, pieces):
        """Section n opens: `before` is the finished previous scene, `pieces` the pictures of the new one."""
        return [self.over(before, pieces[0]["file"], WIPE_CUT, WIPE, os.path.join(self.a.motion, f"wipe_{n}"))] + pieces

    def framed(self, a, b, frame, speed=1.0, badge=None):
        """Part of the recording enlarged inside the terminal window of the S0 frame image."""
        out = self.name()
        cw, ch = TERM_CROP
        x, y, w, h = TERM_BOX
        imgs = ["-i", frame]
        fc = (f"[0:v]setpts=(PTS-STARTPTS)/{speed},fps={FPS},crop={cw}:{ch}:0:0,scale={w}:{h}:flags=lanczos,"
              f"pad={W}:{H}:{x}:{y}:color=0x1e2022[t];[t][1:v]overlay=0:0[v]")
        if badge:
            png = self.name("png")
            badge_png(badge, png)
            imgs += ["-i", png]
        fc += ";[v][2:v]overlay=W-w-40:40[o]" if badge else ";[v]null[o]"
        run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(a - self.t0, 0):.3f}", "-t", f"{b - a:.3f}", "-i", self.src,
             *imgs, "-filter_complex", fc, "-map", "[o]", "-an", *ENC, "-colorspace", "bt470bg", out])
        return {"file": out, "len": dur(out), "still": False}

    def web_step(self, e):
        """One verification on the LiveCheck page. In a recording without `snap` the frame with the result could be
        dropped, so the page showed the previous result until the next step began. The frame recorded at that moment
        (same photo, this result) is then held from the time the result came back."""
        if e.get("snap") or not e["label"].startswith(("impostor", "error")):
            return [self.clip(e["t_start"], e["t_end"], web=True)]
        t, late = e["t_click"] + 0.4, e["t_end"] + 0.19
        return [self.clip(e["t_start"], t, web=True), self.clip(late, late + 0.04, 0.04 / (e["t_end"] - t), web=True)]

    def intro_terminal(self, evs, frame):
        """S0 terminal: the wait of `git clone` is played fast (with the badge), so that the commit is on screen when
        the voice mentions it."""
        clone, rest = evs[0], evs[1:]
        m0, m1, fast = clone["t_enter"] + 0.5, clone["t_end"] - 0.3, 1.3
        out = [self.framed(clone["t_type"], m0, frame),
               self.framed(m0, m1, frame, (m1 - m0) / fast, fast_text((m1 - m0) - fast)),
               self.framed(m1, clone["t_end"], frame)]
        return out + [self.framed(e["t_type"], e["t_end"], frame) for e in rest]

    def results_terminal(self, evs):
        """S4 terminal: the result table is held while the voice reads it, and the wait of the recompute command is played
        fast (with the badge). The recorded browser painted the SynthASpoof half of the table only just after t_end (it
        was printed at t_done, see `screen` in timeline.json), so the held picture is taken from there."""
        show, rec, ls = evs
        m0, m1, fast = rec["t_enter"] + 1, rec["t_done"] - 1, 1.5
        full = show["t_end"] + 0.2  # whole table on screen until `clear` about 1 s after t_end
        return [self.clip(show["t_type"], show["t_type"] + 9.6 - WIPE / FPS),  # NUAA; the voice starts under the wipe
                self.clip(full, full + 0.5, 0.5 / 10.8),             # SynthASpoof, from the words "SynthASpoof: ..."
                self.clip(rec["t_type"], m0),
                self.clip(m0, m1, (m1 - m0) / fast, fast_text((m1 - m0) - fast)),
                self.clip(m1, rec["t_done"] + 2),
                self.clip(ls["t_type"], ls["t_done"] + 2)]

    def still(self, img, seconds=3.0):
        return {"img": img, "len": seconds, "still": True}

    def render_still(self, p):
        out = self.name()
        run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-t", f"{p['len']:.3f}", "-i", p["img"], "-vf",
             f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=white,fps={FPS}",
             "-an", *ENC, out])
        return out

    def command(self, ev):
        """One typed command: real speed, with a fast middle when it waited long."""
        head, tail, fast = TRAIN.get(ev.get("label"), DEFAULT_FAST)
        wait = ev["t_done"] - ev["t_enter"]
        if wait <= 25 or wait <= head + tail + fast:
            return [self.clip(ev["t_type"], ev["t_end"])]
        m0, m1 = ev["t_enter"] + head, ev["t_done"] - tail
        speed = (m1 - m0) / fast
        return [self.clip(ev["t_type"], m0),
                self.clip(m0, m1, speed, fast_text((m1 - m0) - fast)),
                self.clip(m1, ev["t_end"])]

    # -- one scene: pieces + narration -------------------------------------------------------------
    def scene(self, key, pieces, audio_keys=None, audio_files=None):
        audio_keys = audio_keys or [key]
        auds = audio_files or [os.path.join(self.a.tts, f"{k}.mp3") for k in audio_keys]
        auds = [x for x in auds if os.path.exists(x)]
        alen = sum(dur(x) for x in auds) + (0.8 if auds else 0)
        vlen = sum(p["len"] for p in pieces)
        stills = [p for p in pieces if p["still"]]
        if alen > vlen and stills:
            extra = (alen - vlen) / len(stills)
            for p in stills:
                p["len"] += extra
        files = [self.render_still(p) if p["still"] else p["file"] for p in pieces]
        lst = self.name("txt")
        open(lst, "w").write("".join(f"file '{f}'\n" for f in files))
        joined = self.name()
        run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", joined])
        total = max(dur(joined), alen)
        out = self.name()
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", joined]
        for x in auds:
            cmd += ["-i", x]
        if auds:
            ins = "".join(f"[{i + 1}:a]" for i in range(len(auds)))
            fa = f"{ins}concat=n={len(auds)}:v=0:a=1,adelay=300|300,apad,atrim=0:{total:.3f}[a]"
        else:
            cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
            fa = f"[1:a]atrim=0:{total:.3f}[a]"
        fv = f"[0:v]tpad=stop_mode=clone:stop_duration={max(total - dur(joined), 0):.3f}[v]"
        run(cmd + ["-filter_complex", f"{fv};{fa}", "-map", "[v]", "-map", "[a]", *ENC,
                   "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", "-t", f"{total:.3f}", out])
        print(f"  {key:<12} {total:6.1f}s  (pictures {vlen:5.1f}s, voice {alen:5.1f}s)")
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--report", default=os.path.expanduser("~/working_space/.work/biometrics/assets/report"))
    ap.add_argument("--tts", default=os.path.expanduser("~/working_space/.work/biometrics/tts"))
    ap.add_argument("--out", default=os.path.expanduser("~/working_space/.work/biometrics/video/q5.mp4"))
    ap.add_argument("--motion", default=os.path.expanduser("~/working_space/.work/biometrics/remotion-intro/out"),
                    help="folder with " + ", ".join(MOTION) + "; '' = do not use them")
    ap.add_argument("--blur-faces", action="store_true", help="blur the NUAA photos on the LiveCheck page (S5)")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tl = json.load(open(os.path.join(a.rec, "timeline.json")))
    B = Builder(a, tl)
    cmds = {}
    for e in tl["events"]:
        if e.get("cmd") and e.get("scene"):
            e["t_type"] += 0.12  # the recording still shows the previous screen for 1-2 frames after `clear`
            cmds.setdefault(e["scene"], []).append(e)
    web = [e for e in tl["events"] if e.get("scene") == "S5" and "mode" in e]
    rep = lambda f: os.path.join(a.report, f)  # noqa: E731
    files = lambda pat: sorted(__import__("glob").glob(os.path.join(a.rec, "files", pat)))  # noqa: E731

    def term(scene):
        return [p for e in cmds.get(scene, []) if e.get("label") != "cd" for p in B.command(e)]

    title, frame, explainer, s1_voice, outro, s4_charts, s4_voice, s6_dfm, s6_voice, enrol, s5a, s5b, *_ = clips = [os.path.join(a.motion, f) for f in MOTION]
    motion = bool(a.motion) and all(os.path.exists(p) for p in clips)
    print("intro/outro:", a.motion if motion else "no motion clips, using the report images")

    out = []
    print("scenes:")
    if motion:
        s0 = [e for e in cmds.get("S0", []) if e.get("label") != "cd"]
        out.append(B.scene("S0", [B.video(title)] + B.intro_terminal(s0, frame)))
        s1 = [B.video(explainer)]
        out.append(B.scene("S1_name", B.wipe(1, out[-1], s1)[:1]))
        out.append(B.scene("S1", s1, audio_files=[s1_voice]))
    else:
        out.append(B.scene("S0", term("S0")))
        out.append(B.scene("S1", [B.still(rep("fig_pipeline.png")), B.still(rep("fig_fsl.png"))]))
    sec = lambda n, pieces: B.wipe(n, out[-1], pieces) if motion else pieces  # noqa: E731
    out.append(B.scene("S2", sec(2, term("S2"))))
    if "S3a" in cmds:
        out.append(B.scene("S3a", sec(3, term("S3a"))))
    if "S3b" in cmds:
        out.append(B.scene("S3b", term("S3b")))
    if "S4" in cmds and motion:
        out.append(B.scene("S4", sec(4, B.results_terminal(cmds["S4"]))))
        out.append(B.scene("S4_charts", [B.video(s4_charts)], audio_files=[s4_voice]))
    elif "S4" in cmds:
        plots = (files("tmp/recompute/plots/roc_models_comparison.png") + files("tmp/recompute/plots/det_models_comparison.png")
                 + files("runs/e1_fsl_official_s2022/plots/roc_crossdata_*.png")
                 + files("runs/e1_fsl_official_s2022/plots/det_crossdata_*.png"))
        out.append(B.scene("S4", term("S4") + [B.still(p, 2) for p in plots] +
                           [B.still(rep(f), 2) for f in ("tab_nuaa.png", "tab_synth.png", "tab_vs_paper.png")],
                           ["S4", "S4_roc", "S4_det", "S4_models", "S4_seeds", "S4_synth", "S4_paper"]))
    if web:
        enroll = [e for e in web if e["mode"] == "enroll"]
        lead = [] if motion else term("S5")
        if enroll:
            span = enroll[-1]["t_end"] - enroll[0]["t_start"]
            speed = max(1.0, span / 22)
            badge = fast_text(span - span / speed) if speed > 1.05 else None
            lead.append(B.clip(enroll[0]["t_start"], enroll[-1]["t_end"], speed, badge, web=True,
                               recent=enroll[0]["t_click"] + 1.4 - enroll[0]["t_start"]))
        if motion:  # animation under the voice, then the start of the demo (its loading time played fast), then the web page
            out.append(B.scene("S5_enroll", sec(5, [B.video(enrol)]), audio_files=[s5a]))
            chk = [e for e in cmds["S5"] if e.get("label") != "cd"][0]
            m0, m1, fast = chk["t_enter"] + 0.6, chk["t_done"] - 0.3, 1.2
            check = [B.clip(chk["t_type"], m0), B.clip(m0, m1, (m1 - m0) / fast, fast_text((m1 - m0) - fast)),
                     B.clip(m1, chk["t_done"] + 2)]
            out.append(B.scene("S5_check", check))
            out.append(B.scene("S5_web", [B.over(out[-1], lead[0]["file"], 0, 12)] + lead, audio_files=[s5b]))
        else:
            out.append(B.scene("S5_enroll", lead))
        for e in web:
            if e["mode"] == "enroll":
                continue
            key = "S5_" + e["label"].split()[0]
            out.append(B.scene(key, B.web_step(e)))
    if "S6" in cmds and motion:
        q1, q2, q3 = cmds["S6"]  # the q2 command is typed under the end of the first paragraph, then the chart opens
        out.append(B.scene("S6_1", sec(6, B.command(q1)) + [B.clip(q2["t_type"], q2["t_done"] + 1)]))
        out.append(B.scene("S6_2", [B.video(s6_dfm)], audio_files=[s6_voice]))
        out.append(B.scene("S6_3", B.command(q3)))
        ablation = os.path.join(a.motion, "s6_ablation.mp4")
        if os.path.exists(ablation):
            out.append(B.scene("S6_abl", [B.video(ablation)], ["S6_k3", "S6_h3", "S6_e3", "S6_end"]))
    elif "S6" in cmds:
        out.append(B.scene("S6", term("S6") + [B.still(p, 3) for p in files("tmp/q2/*.png")], ["S6_1", "S6_2", "S6_3"]))
    out.append(B.scene("S7", [B.video(outro)] if motion else [B.still(rep("tab_assign.png"), 4)]))

    lst = B.name("txt")
    open(lst, "w").write("".join(f"file '{f}'\n" for f in out))
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
         "-movflags", "+faststart", a.out])
    print(f"video: {a.out}  {dur(a.out) / 60:.2f} min")


if __name__ == "__main__":
    main()
