"""Ablation switches for the official UniDefense FSL (commit 6213c4e): DFM off and SIM off.

Run after apply_compat.py on a copy of the official repo (it edits model/fsl.py in place):
  python seminar2/lanes/kiet/patches/ablation_switches.py /path/to/UniDefense

Adds two switches to FSL, read in FSL.__init__ from a keyword argument (so a YAML model
config can set them) or, if the keyword is absent, from an environment variable:
  disable_dfm / FSL_DISABLE_DFM=1  Dynamic Frequency Masking never masks. The coin flip
      `np.random.rand() > 0.5` is still drawn, so the NumPy random stream matches full FSL.
  disable_sim / FSL_DISABLE_SIM=1  Style-Inhibited Modulation is the identity on F'
      (attention_head returns its input feature). The decoder and the frequency
      reconstruction loss are untouched. The same identity applies inside the DFM
      pseudo-forward, so the two paths stay consistent.
With both switches off (the default) the forward pass is the released code, unchanged.

Caveat: with SIM off, theta/phi receive no gradient. train_synthaspoof.py does not use DDP,
so this is harmless there; the official engine's DDP would need find_unused_parameters=True.

The patch is idempotent and fails loudly if the upstream text is not found exactly once.
"""
import sys
from pathlib import Path

MARK = "# [ablation_switches]"
PATCHES = [
    # 1. os for the environment-variable fallback
    ("import math\n",
     f"import math\nimport os  {MARK}\n"),
    # 2. read the switches once, at construction
    ("        self.mc_steps = mc_steps\n",
     "        self.mc_steps = mc_steps\n"
     f"        {MARK} DFM / SIM ablation switches (keyword first, environment variable as fallback)\n"
     "        self.disable_dfm = bool(kwargs.get(\"disable_dfm\", os.environ.get(\"FSL_DISABLE_DFM\", \"0\") == \"1\"))\n"
     "        self.disable_sim = bool(kwargs.get(\"disable_sim\", os.environ.get(\"FSL_DISABLE_SIM\", \"0\") == \"1\"))\n"),
    # 3. DFM off: the coin is still drawn (same RNG stream), the mask is never applied
    ("            if np.random.rand() > 0.5:\n",
     f"            if np.random.rand() > 0.5 and not self.disable_dfm:  {MARK}\n"),
    # 4. SIM off: identity on F'
    ("    def attention_head(self, corr, feat):\n",
     "    def attention_head(self, corr, feat):\n"
     f"        if self.disable_sim:  {MARK} SIM off: identity on F'\n"
     "            return feat\n"),
]


def apply(repo) -> list[str]:
    p = Path(repo) / "model" / "fsl.py"
    s = p.read_text(encoding="utf-8")
    msgs = []
    if MARK in s:
        # already patched: verify every edit is present
        missing = [new for _, new in PATCHES if new not in s]
        if missing:
            sys.exit(f"ABLATION PATCH: {p} partly patched, missing {len(missing)} edit(s)")
        return [f"already patched: {p}"]
    for old, new in PATCHES:
        n = s.count(old)
        if n != 1:
            sys.exit(f"ABLATION PATCH FAILED {p}: expected 1 match, found {n}: {old.strip()[:60]!r}")
        s = s.replace(old, new)
        msgs.append(f"patched: {old.strip()[:60]!r}")
    p.write_text(s, encoding="utf-8")
    return msgs


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python ablation_switches.py /path/to/UniDefense")
    print("\n".join(apply(sys.argv[1])))
