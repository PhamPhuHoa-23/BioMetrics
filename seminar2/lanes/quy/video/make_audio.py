"""Read narration.md aloud, one audio file per section: VieNeu-TTS v3 Turbo on this Mac (default, free, reads
Vietnamese with English terms) or the ElevenLabs API.

  python make_audio.py --values values.json --voice "Minh Quân"          # VieNeu (env vieneu, tts_vieneu.py)
  python make_audio.py --engine elevenlabs --values values.json --voice <id>

  python make_audio.py --values values.json                       # all sections
  python make_audio.py --values values.json --only S0 S5_error    # some sections
  python make_audio.py --list-voices                              # voices on the account (name, id, labels)

Key: ELEVENLABS_API_KEY, read from the environment or from ~/working_space/.env (never printed, never written).
Voice: --voice or ELEVENLABS_VOICE_ID. Model: --model (default eleven_v3; eleven_flash_v2_5 also reads Vietnamese).
Output: ~/working_space/.work/biometrics/tts/<section>.mp3 and durations.json. A section is sent again only when
its text, voice or model changed (hash in the file name), so a rerun does not spend characters twice.
Without a key, --fallback-say makes a timing draft with macOS `say` (not for the final video). Nothing is played.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.expanduser("~/working_space/.work/biometrics/tts")
API = "https://api.elevenlabs.io/v1"


def api_key():
    k = os.environ.get("ELEVENLABS_API_KEY")
    if k:
        return k.strip()
    env = os.path.expanduser("~/working_space/.env")
    if os.path.exists(env):
        for line in open(env):
            m = re.match(r"\s*(?:export\s+)?ELEVENLABS_API_KEY\s*=\s*['\"]?([^'\"\s#]+)", line)
            if m:
                return m.group(1)
    return None


def sections(path):
    out, key = {}, None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^## (\S+)\s*$", line)
        if m:
            key = m.group(1)
            out[key] = []
        elif key and line.strip() and not line.startswith(">"):
            out[key].append(line.strip())
    return {k: " ".join(v) for k, v in out.items()}


def vi_number(v):
    """0.9535 -> '0,9535' (Vietnamese decimal comma, read correctly by the voice)."""
    return str(v).replace(".", ",") if isinstance(v, float) or re.fullmatch(r"\d+\.\d+", str(v)) else str(v)


def fill(text, values):
    text = re.sub(r"\{(\w+)\}", lambda m: vi_number(values[m.group(1)]) if m.group(1) in values else m.group(0), text)
    missing = re.findall(r"\{\w+\}", text)
    return text, missing


DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()


def respell(text, table=os.path.join(HERE, "pron.tsv")):
    """Spoken form for the voice only: terms from pron.tsv, then decimals digit by digit (0,954 -> không phẩy chín năm bốn)."""
    pairs = [l.rstrip("\n").split("\t") for l in open(table, encoding="utf-8") if l.strip() and not l.startswith("#")]
    for w, say in sorted(pairs, key=lambda p: -len(p[0])):
        text = re.sub(rf"(?<![\w-]){re.escape(w)}(?![\w-])", say, text)
    return re.sub(r"(?<![\d.,])(\d+),(\d+)(?!\d)(?!,\d)",
                  lambda m: f"{m.group(1)} phẩy " + " ".join(DIGITS[int(c)] for c in m.group(2)), text)


def call(path, key, body=None):
    req = urllib.request.Request(f"{API}{path}", data=json.dumps(body).encode() if body else None,
                                 headers={"xi-api-key": key, "Content-Type": "application/json",
                                          "Accept": "audio/mpeg" if body else "application/json"},
                                 method="POST" if body else "GET")
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"ElevenLabs {path.split('?')[0]}: HTTP {e.code} {e.read()[:400].decode(errors='replace')}")


def duration(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return round(float(p.stdout.strip() or 0), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--narration", default=os.path.join(HERE, "narration.md"))
    ap.add_argument("--values", help="values.json with the numbers of the recorded run")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--engine", choices=["vieneu", "elevenlabs"], default="vieneu")
    ap.add_argument("--voice", default=None, help="VieNeu preset name, or ElevenLabs voice id")
    ap.add_argument("--model", default="eleven_v3")
    ap.add_argument("--stability", type=float, default=0.5)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--list-voices", action="store_true")
    ap.add_argument("--fallback-say", action="store_true", help="no key: timing draft with macOS say -v Linh")
    ap.add_argument("--dry-run", action="store_true", help="print texts and character count, call nothing")
    ap.add_argument("--no-respell", action="store_true", help="send the text as written (pron.tsv not applied)")
    a = ap.parse_args()
    key = api_key() if a.engine == "elevenlabs" else None
    if a.engine == "elevenlabs" and not a.voice:
        a.voice = os.environ.get("ELEVENLABS_VOICE_ID")
    vieneu_py = os.path.expanduser("~/miniconda3/envs/vieneu/bin/python")
    venv = {**os.environ, "HF_HOME": os.path.expanduser("~/working_space/.work/hf")}

    if a.list_voices and a.engine == "vieneu":
        subprocess.run([vieneu_py, os.path.join(HERE, "tts_vieneu.py"), "--list-voices"], env=venv, check=True)
        return
    if a.list_voices:
        if not key:
            sys.exit("ELEVENLABS_API_KEY is not set (add it to ~/working_space/.env)")
        for v in json.loads(call("/voices", key))["voices"]:
            print(f"{v['voice_id']}  {v['name']:<28} {json.dumps(v.get('labels', {}), ensure_ascii=False)}")
        return

    values = json.load(open(a.values)) if a.values else {}
    secs = sections(a.narration)
    keys = a.only or list(secs)
    todo, total = {}, 0
    for k in keys:
        text, missing = fill(secs[k], values)
        if missing:
            sys.exit(f"{k}: no value for {missing}; fill values.json first (no guessed numbers are read)")
        todo[k] = text if a.no_respell else respell(text)
        total += len(text)
    print(f"{len(todo)} sections, {total} characters")
    if a.dry_run:
        for k, t in todo.items():
            print(f"\n## {k} ({len(t)})\n{t}")
        return

    os.makedirs(OUT, exist_ok=True)
    use_say = a.engine == "elevenlabs" and not key
    if use_say and not a.fallback_say:
        sys.exit("ELEVENLABS_API_KEY is not set; add it to ~/working_space/.env, or use --fallback-say for a draft")
    if a.engine == "elevenlabs" and not use_say and not a.voice:
        sys.exit("no voice: pass --voice <id> or set ELEVENLABS_VOICE_ID (see --list-voices)")
    dur_file = os.path.join(OUT, "durations.json")
    durs = json.load(open(dur_file)) if os.path.exists(dur_file) else {}
    for k, text in todo.items():
        tag = hashlib.sha256(f"{a.engine}|{a.voice}|{a.model}|{a.stability}|{a.speed}|{use_say}|{text}".encode()).hexdigest()[:10]
        mp3 = os.path.join(OUT, f"{k}.{tag}.mp3")
        if not os.path.exists(mp3):
            if a.engine == "vieneu":
                txt, wav = mp3[:-4] + ".txt", mp3[:-4] + ".wav"
                open(txt, "w", encoding="utf-8").write(text)
                cmd = [vieneu_py, os.path.join(HERE, "tts_vieneu.py"), "--text-file", txt, "--out", wav]
                subprocess.run(cmd + (["--voice", a.voice] if a.voice else []), env=venv, check=True,
                               stdout=subprocess.DEVNULL)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "192k", mp3], check=True)
                os.remove(txt)
                os.remove(wav)
            elif use_say:
                aiff = mp3[:-4] + ".aiff"
                subprocess.run(["say", "-v", "Linh", "-o", aiff, text], check=True)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", aiff, mp3], check=True)
                os.remove(aiff)
            else:
                body = {"text": text, "model_id": a.model, "language_code": "vi",
                        "voice_settings": {"stability": a.stability, "similarity_boost": 0.75, "speed": a.speed}}
                open(mp3, "wb").write(call(f"/text-to-speech/{a.voice}?output_format=mp3_44100_128", key, body))
        link = os.path.join(OUT, f"{k}.mp3")
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.basename(mp3), link)
        durs[k] = {"file": os.path.basename(mp3), "seconds": duration(mp3), "chars": len(text),
                   "engine": "vieneu" if a.engine == "vieneu" else "say" if use_say else f"elevenlabs:{a.model}"}
        print(f"{k:<12} {durs[k]['seconds']:6.1f}s  {durs[k]['engine']}")
    json.dump(durs, open(dur_file, "w"), indent=1)
    print("total", round(sum(d["seconds"] for d in durs.values()), 1), "s ->", OUT)


if __name__ == "__main__":
    main()
