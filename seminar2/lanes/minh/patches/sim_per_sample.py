"""H3 single change: SIM normalised by the maximum of each sample instead of the whole batch.

Official UniDefense FSL (commit 6213c4e, model/fsl.py) ends the style weight with
    style_resi = style_resi / style_resi.max()
where style_resi has shape (batch, channels), so one image's weights depend on the other images in its batch
(measured: up to 0.147 score change between batch 96 and batch 1, seminar2/lanes/minh/h2q3_audit/audit/h2_q3.json, models.*.q3_batch).
The switch divides by the per-sample maximum over channels instead.

Switch: keyword `sim_per_sample` or environment variable FSL_SIM_PER_SAMPLE=1. Default off: the forward pass is the
released code, unchanged. Apply after ablation_switches.py or alone; idempotent; fails loudly on upstream drift.
  python seminar2/lanes/minh/patches/sim_per_sample.py /path/to/UniDefense
"""
import sys
from pathlib import Path

MARK = "# [sim_per_sample]"
PATCHES = [
    ("        self.mc_steps = mc_steps\n",
     "        self.mc_steps = mc_steps\n"
     f"        {MARK} H3 switch: SIM max per sample instead of over the batch\n"
     "        self.sim_per_sample = bool(kwargs.get(\"sim_per_sample\", __import__(\"os\").environ.get(\"FSL_SIM_PER_SAMPLE\", \"0\") == \"1\"))\n"),
    ("        style_resi = style_resi / style_resi.max()\n",
     f"        if self.sim_per_sample:  {MARK}\n"
     "            style_resi = style_resi / style_resi.max(dim=-1, keepdim=True).values\n"
     "        else:\n"
     "            style_resi = style_resi / style_resi.max()\n"),
]


def apply(repo) -> list[str]:
    p = Path(repo) / "model" / "fsl.py"
    s = p.read_text(encoding="utf-8")
    if MARK in s:
        missing = [new for _, new in PATCHES if new not in s]
        if missing:
            sys.exit(f"SIM PER-SAMPLE PATCH: {p} partly patched, missing {len(missing)} edit(s)")
        return [f"already patched: {p}"]
    msgs = []
    for old, new in PATCHES:
        n = s.count(old)
        if n != 1:
            sys.exit(f"SIM PER-SAMPLE PATCH FAILED {p}: expected 1 match, found {n}: {old.strip()[:60]!r}")
        s = s.replace(old, new, 1)
        msgs.append(f"patched: {old.strip()[:60]!r}")
    p.write_text(s, encoding="utf-8")
    return msgs


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python sim_per_sample.py /path/to/UniDefense")
    print("\n".join(apply(sys.argv[1])))
