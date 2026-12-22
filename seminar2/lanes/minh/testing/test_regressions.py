"""One test per confirmed defect. On commit 3f5ab3f 29 of these 31 cases fail; the letter is the id used in RESULT.md."""
from __future__ import annotations

import gzip
import json

import cv2
import numpy as np
import pytest

import core
import infer
import verify
from seminar2.eval import metrics as M
from seminar2.eval.aggregate_runs import aggregate_runs

NAN = float("nan")


def _t():
    """The demo test module owns the fake PAD model, the fake embedder and the synthetic images."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import test_verify
    return test_verify


@pytest.fixture()
def api():
    T = _t()
    app = T.server.create_app(T.FakePAD().eval(), "cpu", warmup=False, embedder=T.FakeEmbedder())
    client = T.TestClient(app, raise_server_exceptions=False)
    client.live = T._image(T._identity(1), noise_seed=1)
    client.attack = T._image(T._identity(1), noise_seed=1, attack=True)
    client.ask = lambda url, img, **form: T._post(client, url, img, **form)
    client.names = lambda: [e["name"] for e in client.get("/api/gallery").json()["entries"]]
    return client


# ------------------------------------------------------------------ S: the demo server
@pytest.mark.parametrize("thr", ["nan", "inf", "2", "-1"])
def test_S1_bad_pad_threshold_never_opens_the_gate(api, thr):
    assert api.ask("/api/enroll", api.attack, name="Mallory", threshold=thr).status_code == 400
    assert api.names() == []
    assert api.ask("/api/predict", api.attack, threshold=thr).status_code == 400
    assert api.ask("/api/enroll", api.live, name="An").status_code == 200
    assert api.ask("/api/verify", api.attack, name="An", threshold=thr).status_code == 400
    assert api.ask("/api/identify", api.attack, threshold=thr).status_code == 400


def test_S2_non_finite_model_score_is_not_live():
    T = _t()

    class Broken(T.FakePAD):
        def forward(self, x):
            return {k: v * NAN for k, v in super().forward(x).items()}

    c = T.TestClient(T.server.create_app(Broken().eval(), "cpu", warmup=False, embedder=T.FakeEmbedder()),
                     raise_server_exceptions=False)
    r = T._post(c, "/api/enroll", T._image(T._identity(1), noise_seed=1), name="An")
    assert r.status_code == 500 and "non-finite" in r.json()["error"]
    assert c.get("/api/gallery").json()["entries"] == []
    assert T.server._pad_label(NAN, 0.5) == "spoof"


def test_S3_empty_upload_is_a_client_error(api):
    assert api.ask("/api/predict", b"").status_code == 400
    assert api.ask("/api/identify", b"").status_code == 400


@pytest.mark.parametrize("shape", [(1, 1), (3, 3), (1, 300)])
def test_S4_tiny_image_means_no_face(api, shape):
    img = cv2.imencode(".png", np.full((*shape, 3), 128, np.uint8))[1].tobytes()
    r = api.ask("/api/predict", img, cropped="0")
    assert r.status_code == 200 and r.json()["found"] is False


def test_S4_face_box_inside_the_margin_means_no_face(monkeypatch):
    monkeypatch.setattr(infer, "_boxes", lambda frame, det: [(0, 0, 10, 10)])
    assert infer.crop_with_face_box(np.zeros((100, 100, 3), np.uint8), None) == (None, None, None)


@pytest.mark.parametrize("thr", ["nan", "-5", "inf"])
def test_S5_bad_match_threshold_is_refused(api, thr):
    api.ask("/api/enroll", api.live, name="An")
    assert api.ask("/api/verify", api.live, name="An", match_threshold=thr).status_code == 400


def test_S6_names_are_cleaned_the_same_way_everywhere(api):
    assert api.ask("/api/enroll", api.live, name=" An ").status_code == 200
    assert api.ask("/api/verify", api.live, name=" An ").json()["decision"] == "accept"


@pytest.mark.parametrize("bad", [np.full(512, NAN), np.zeros(512), np.ones(3)])
def test_S7_unusable_embedding_never_reaches_a_template(bad):
    g = verify.Gallery()
    good = np.random.default_rng(0).standard_normal(512)
    g.enroll("An", good)
    with pytest.raises(ValueError):
        g.enroll("An", bad)
    assert g.entries() == [{"name": "An", "n_samples": 1}]
    assert verify.verify_1to1(good, g.template("An"), 0.99)["accept"]


def test_S8_crash_while_saving_keeps_the_old_gallery(tmp_path, monkeypatch):
    g = verify.Gallery(tmp_path)
    g.enroll("An", np.random.default_rng(0).standard_normal(512))
    from pathlib import Path
    write = Path.write_text

    def half(self, text, **kw):
        write(self, text[: len(text) // 2], **kw)
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", half)
    with pytest.raises(OSError):
        g.enroll("Binh", np.random.default_rng(1).standard_normal(512))
    monkeypatch.undo()
    assert verify.Gallery(tmp_path).names() == ["An"]


# ------------------------------------------------------------------ M: the metrics module
@pytest.mark.parametrize("thr", [NAN, float("inf"), float("-inf")])
def test_M1_non_finite_threshold_is_refused(thr):
    with pytest.raises(ValueError, match="finite"):
        M.evaluate_predictions([0, 0, 1, 1], [0.9, 0.8, 0.1, 0.2], threshold=thr)


def test_M2_eer_breaks_exact_ties_by_hter():
    y = [0] * 6 + [1] * 2
    s = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.2, 0.6]
    live, spoof = np.array(s[:6]), np.array(s[6:])
    hter, thr = M._find_eer_threshold(np.array(y), np.array(s))
    grid = [(abs((spoof < t).sum() * 6 - (live >= t).sum() * 2), (spoof < t).sum() * 6 + (live >= t).sum() * 2)
            for t in np.linspace(-0.1, 1.1, 121)]
    assert hter == pytest.approx(min(grid)[1] / 24)
    for i in range(400):
        rng = np.random.default_rng(i)
        nl, ns = rng.integers(1, 30, 2)
        live, spoof = rng.integers(0, 6, nl), rng.integers(0, 6, ns)
        best = min((abs((spoof < t).sum() * nl - (live >= t).sum() * ns), (spoof < t).sum() * nl + (live >= t).sum() * ns)
                   for t in range(7))
        got = M._find_eer_threshold(np.r_[np.zeros(nl, int), np.ones(ns, int)], np.r_[live, spoof].astype(float))[0]
        assert got == pytest.approx(best[1] / (2 * nl * ns))


def test_M3_apcer_criterion_describes_its_own_threshold():
    live, spoof = np.array([0.1, 0.5, 0.5, 0.2]), np.array([0.5, 0.6, 0.7, 0.8])
    r = M.select_dev_threshold([0] * 4 + [1] * 4, np.r_[live, spoof], criterion="apcer", target_rate=0.25)
    assert r["dev_apcer"] == np.mean(spoof < r["threshold"]) <= 0.25
    assert r["dev_live_tpr"] == np.mean(live < r["threshold"])


def test_M4_fractional_labels_are_refused():
    with pytest.raises(ValueError):
        M.roc_auc_exact([0, 0.7, 1], [0.1, 0.2, 0.3])


def test_M5_neighbouring_floats_and_huge_scores_keep_a_working_threshold():
    a, b = 0.5, float(np.nextafter(0.5, 1))
    t = M.select_dev_threshold([0, 1], [a, b])["threshold"]
    assert a < t <= b
    assert M.bpcer_at_apcer([1e12], [1e12], 1.0)["threshold"] > 1e12


def test_M6_non_finite_scores_are_refused_everywhere():
    with pytest.raises(ValueError):
        M.bpcer_at_apcer([0.1, NAN], [0.9], 0.05)
    with pytest.raises(ValueError):
        M.paired_bootstrap_ci([1.0, NAN], [0.0, 0.0])
    with pytest.raises(ValueError, match="Length"):
        M.select_dev_threshold([0, 1], [0.1, 0.9, 0.5])


# ------------------------------------------------------------------ A: aggregation over seeds
def _run(root, model, seed, y, scores, report=True):
    d = root / f"{model}_{seed}"
    d.mkdir()
    rep = {"auc": 0.9, "hter": 0.1, "iso_30107_3": {"worst_case_apcer": 0.2, "bpcer": 0.1, "iso_acer": 0.15,
                                                   "worst_attack_types": ["print"]}} if report else None
    (d / "results.json").write_text(json.dumps({"model": model, "seed": seed, "checkpoints": {"final": {"test_report": rep}}}))
    with gzip.open(d / "predictions.json.gz", "wt") as fh:
        json.dump({"final": {"test": {"y": y, "scores": scores}}}, fh)
    return d


def test_A1_seeds_with_different_items_are_refused(tmp_path):
    runs = [_run(tmp_path, "m", 1, [0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]), _run(tmp_path, "m", 2, [1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2])]
    with pytest.raises(ValueError, match="differ"):
        aggregate_runs(runs)


def test_A2_models_with_different_items_are_not_paired(tmp_path):
    runs = [_run(tmp_path, "a", 1, [0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]), _run(tmp_path, "b", 1, [1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2])]
    assert aggregate_runs(runs)["paired_two_level_bootstrap"] == {}


def test_A3_a_missing_report_is_not_a_zero(tmp_path):
    y, s = [0, 1], [0.1, 0.9]
    out = aggregate_runs([_run(tmp_path, "a", 1, y, s), _run(tmp_path, "a", 2, y, s, report=False),
                          _run(tmp_path, "b", 1, y, s, report=False)])["models"]
    assert (out["a"]["n_seeds"], out["a"]["seeds_without_report"]) == (1, [2])
    assert out["b"]["n_seeds"] == 0 and out["b"]["hter_mean"] is None


# ------------------------------------------------------------------ P: post-hoc helpers
def test_P1_undefined_inputs_are_named():
    with pytest.raises(ValueError, match="at least one"):
        core.op_metrics([0, 0], ["live"] * 2, [0.1, 0.2], 0.5)
    with pytest.raises(ValueError, match="constant"):
        core.zfuse([1.0], [1.0], [3.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        core.enrollment_threshold([])
    with pytest.raises(ValueError):
        core.enrollment_threshold([0.1, 0.2], 1.0)


def test_P2_adabn_restores_momentum_also_after_an_error():
    torch = pytest.importorskip("torch")
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 1), torch.nn.BatchNorm2d(2, momentum=0.01)).eval()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    core.adabn(net, [torch.randn(4, 3, 8, 8)], lambda m, x: m(x))
    assert net[1].momentum == 0.01
    net.load_state_dict(before)
    with pytest.raises(ValueError):
        core.adabn(net, [torch.randn(4, 3, 8, 8), torch.randn(1, 3, 8, 8)], lambda m, x: m(x))
    assert net[1].momentum == 0.01 and not net[1].training
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())
