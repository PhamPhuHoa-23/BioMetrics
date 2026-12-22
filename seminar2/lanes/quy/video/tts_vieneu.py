"""Read text aloud with VieNeu-TTS v3 Turbo (Apache-2.0, Vietnamese-English code-switching, CPU via ONNX).

Runs in its own conda env (vieneu), called by make_audio.py --engine vieneu:
  ~/miniconda3/envs/vieneu/bin/python tts_vieneu.py --voice "Minh Quân" --text-file in.txt --out out.wav
  ~/miniconda3/envs/vieneu/bin/python tts_vieneu.py --list-voices
Model files are cached under HF_HOME (make_audio.py sets ~/working_space/.work/hf).
"""
import argparse

from vieneu import Vieneu

ap = argparse.ArgumentParser()
ap.add_argument("--voice")
ap.add_argument("--text-file")
ap.add_argument("--out")
ap.add_argument("--temperature", type=float, default=0.8)  # the model card's most stable setting
ap.add_argument("--list-voices", action="store_true")
a = ap.parse_args()
tts = Vieneu()
if a.list_voices:
    for label, vid in tts.list_preset_voices():
        print(f"{vid}\t{label}")
else:
    text = open(a.text_file, encoding="utf-8").read().strip()
    kw = {"voice": a.voice} if a.voice else {}
    try:
        audio = tts.infer(text, temperature=a.temperature, **kw)
    except TypeError:  # older SDK without the temperature keyword
        audio = tts.infer(text, **kw)
    tts.save(audio, a.out)
    print("wrote", a.out)
