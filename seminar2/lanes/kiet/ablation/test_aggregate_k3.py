"""Tests for aggregate_k3.py: pairing by key, strata, duplicate keys, control lookup."""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate_k3 as ak  # noqa: E402


def _items(rng: random.Random, shift: float) -> list[dict]:
    out = []
    for i in range(30):
        live = i < 14
        ext = "mp4" if i % 3 == 0 else "jpg"
        s = rng.random() * 0.5 + (0.0 if live else 0.4 + shift)
        out.append({"file": f"p{i}.{ext}", "type": "live" if live else "replay_screen", "source": "unidata_antispoofing",
                    "id": f"p{i}", "scores": {"final": s, "best_dev": s}})
    return out


def _write_run(root: Path, model: str, seed: int, items: list[dict], nuaa: list[dict]) -> Path:
    d = root / f"{model}_s{seed}"
    d.mkdir(parents=True)
    (d / "results.json").write_text(json.dumps({"model": model, "seed": seed}), encoding="utf-8")
    preds = {"final": {"test": {"y": [0, 1, 0, 1], "scores": [0.1, 0.9, 0.2, 0.8]}},
             "crossdata_unidata_axon": items, "crossdata_nuaa": nuaa}
    with gzip.open(d / "predictions.json.gz", "wt", encoding="utf-8") as f:
        json.dump(preds, f)
    return d


def _nuaa(rng: random.Random) -> list[dict]:
    return [{"file": f"n{i}.jpg", "type": "live" if i < 20 else "print_nuaa", "scores": {"final": rng.random() + (0 if i < 20 else 0.3)}}
            for i in range(50)]


def test_order_does_not_change_result(tmp_path: Path) -> None:
    """Shuffling the item order of one run must give the same paired result (pairing by key)."""
    rng = random.Random(0)
    dirs, dirs_shuf = [], []
    for seed in (1, 2, 3):
        for model, shift in (("fsl_official", 0.0), ("fsl_official_nodfm", -0.2)):
            items, nuaa = _items(rng, shift), _nuaa(rng)
            dirs.append(_write_run(tmp_path / "a", model, seed, items, nuaa))
            items2, nuaa2 = list(items), list(nuaa)
            random.Random(seed).shuffle(items2)
            random.Random(seed + 9).shuffle(nuaa2)
            dirs_shuf.append(_write_run(tmp_path / "b", model, seed, items2, nuaa2))
    s1 = ak.aggregate(dirs, "fsl_official", "final", 200)
    s2 = ak.aggregate(dirs_shuf, "fsl_official", "final", 200)
    for k in s1["paired"]:
        assert s1["paired"][k]["per_seed_diff"] == pytest.approx(s2["paired"][k]["per_seed_diff"])
        assert s1["paired"][k]["ci95_diff"] == pytest.approx(s2["paired"][k]["ci95_diff"])
    assert {k.split("|")[2] for k in s1["paired"] if "unidata" in k} == {"all", "image_only", "video_only"}
    assert any("crossdata_nuaa" in k for k in s1["paired"])


def test_strata_split_by_extension(tmp_path: Path) -> None:
    rng = random.Random(1)
    dirs = [_write_run(tmp_path, m, 1, _items(rng, 0.0), _nuaa(rng)) for m in ("fsl_official", "x")]
    s = ak.aggregate(dirs, "fsl_official", "final", 50)
    c_all = s["paired"]["x_minus_fsl_official|crossdata_unidata_axon|all"]
    c_img = s["paired"]["x_minus_fsl_official|crossdata_unidata_axon|image_only"]
    c_vid = s["paired"]["x_minus_fsl_official|crossdata_unidata_axon|video_only"]
    assert c_img["n_live"] + c_vid["n_live"] == c_all["n_live"] == 14
    assert c_img["n_spoof"] + c_vid["n_spoof"] == c_all["n_spoof"] == 16


def test_same_file_under_two_attack_types_is_not_a_duplicate() -> None:
    a = {"file": "s1.mp4", "type": "print_cutout", "source": "u", "id": "s1", "scores": {"final": 0.5}}
    b = dict(a, type="print_a4")
    out = ak.load_split({"crossdata_unidata_axon": [a, b]}, "crossdata_unidata_axon", "final")
    assert len(out) == 2
    # a true repeat (Axon mannequin folders reuse file names) gets an occurrence index instead of colliding
    rep = ak.load_split({"crossdata_unidata_axon": [a, dict(a, scores={"final": 0.9})]}, "crossdata_unidata_axon", "final")
    k = ak.item_key("crossdata_unidata_axon", a)
    assert rep[k][1] == 0.5 and rep[k + "#1"][1] == 0.9


def test_missing_control_exits(tmp_path: Path) -> None:
    rng = random.Random(2)
    d = _write_run(tmp_path, "x", 1, _items(rng, 0.0), _nuaa(rng))
    with pytest.raises(SystemExit):
        ak.aggregate([d], "fsl_official", "final", 10)


def test_verdict() -> None:
    assert ak.verdict([-0.2, -0.01], [-0.3, -0.02]) == "removing hurts"
    assert ak.verdict([0.01, 0.2], [0.02, 0.1]) == "removing helps"
    assert ak.verdict([-0.1, 0.1], [-0.2, 0.2]) == "no detectable difference"
    # bootstrap excludes 0 but the t interval over seeds does not: no claim
    assert ak.verdict([0.24, 0.28], [-0.1, 0.6]) == "no detectable difference"
    assert ak.verdict([0.24, 0.28], None) == "one seed: not decidable"


def test_t_interval_matches_formula(tmp_path: Path) -> None:
    rng = random.Random(3)
    dirs = []
    for seed in (1, 2, 3):
        for model, shift in (("fsl_official", 0.0), ("x", -0.1)):
            dirs.append(_write_run(tmp_path, model, seed, _items(rng, shift), _nuaa(rng)))
    c = ak.aggregate(dirs, "fsl_official", "final", 50)["paired"]["x_minus_fsl_official|crossdata_nuaa|all"]
    import statistics as st
    d = c["per_seed_diff"]
    h = 4.303 * st.stdev(d) / 3 ** 0.5
    assert c["ci95_diff_t"] == pytest.approx([st.mean(d) - h, st.mean(d) + h])
