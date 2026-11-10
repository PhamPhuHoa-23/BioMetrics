"""Sensitivity sweep for toy_dfm.py: vary shortcut and stable-cue amplitudes."""
import json
import sys
import numpy as np
import toy_dfm as T

if __name__ == "__main__":
    np.seterr(all="ignore")
    seeds = list(range(5))
    rows = []
    for short_amp in (0.8, 1.2, 1.6):
        for stable_amp in (0.25, 0.35, 0.5):
            base = dict(stable_band=3, stable_amp=stable_amp, short_amp=short_amp, b_src=6, b_tgt=7)
            r0 = T.run(dict(base, stable_ch=1, short_ch=0), seeds)
            r1 = T.run(dict(base, stable_ch=0, short_ch=1), seeds)
            rows.append({"short_amp": short_amp, "stable_amp": stable_amp,
                         "shortcut_in_ch0": r0, "shortcut_in_ch1": r1})
    json.dump({"seeds": seeds, "rows": rows}, sys.stdout, indent=1)
