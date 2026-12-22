"""Property tests (Hypothesis) and cross-checks against scikit-learn, for rules that must hold on any input."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest
from conftest import pull
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sklearn.metrics import roc_auc_score, roc_curve

import core
import infer
import verify
from seminar2.data import synthaspoof as D
from seminar2.eval import metrics as M
from seminar2.eval.plots import compute_roc_det_curves

settings.register_profile("bm", max_examples=int(os.environ.get("BM_EXAMPLES", "200")), deadline=None, derandomize=True, database=None,
                          suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
settings.load_profile("bm")

prob = st.one_of(st.floats(0, 1), st.sampled_from([0.0, 0.25, 0.5, 0.75, 1.0]))
some = st.lists(prob, min_size=1, max_size=30)


def stack(live, spoof):
    return np.r_[np.zeros(len(live), int), np.ones(len(spoof), int)], np.r_[live, spoof].astype(float)


# ------------------------------------------------------------------ metrics
@given(some, some)
def test_auc_and_roc_agree_with_sklearn(live, spoof):
    y, s = stack(live, spoof)
    assert M.roc_auc_exact(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert M.roc_auc_exact(1 - y, s) == pytest.approx(1 - M.roc_auc_exact(y, s), abs=1e-12)
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    for q in (0.01, 0.05, 0.2):
        r = M.tpr_at_fpr_strict(np.array(spoof), np.array(live), q)
        assert r["tpr"] == pytest.approx(tpr[fpr <= q + 1e-12].max())
        assert np.mean(np.array(live) >= r["threshold"]) == pytest.approx(r["actual_fpr"])
        assert np.mean(np.array(spoof) >= r["threshold"]) == pytest.approx(r["tpr"])


@given(some, some, st.lists(st.sampled_from(["print", "replay", "mask"]), min_size=30, max_size=30), prob)
def test_report_is_consistent_with_its_parts(live, spoof, kinds, thr):
    y, s = stack(live, spoof)
    types = ["live"] * len(live) + kinds[: len(spoof)]
    r = M.evaluate_predictions(y, s, threshold=thr, attack_types=types)
    iso, n = r["iso_30107_3"], r["iso_30107_3"]["per_attack_counts"]
    assert sum(n.values()) == len(spoof)
    assert sum(iso["per_attack_apcer"][k] * n[k] for k in n) / len(spoof) == pytest.approx(iso["pooled_apcer"])
    assert sum(r["per_attack_auc"][k] * n[k] for k in n) / len(spoof) == pytest.approx(r["auc"])
    assert r["hter"] == pytest.approx((iso["pooled_apcer"] + iso["bpcer"]) / 2)
    assert iso["worst_case_apcer"] >= iso["pooled_apcer"] - 1e-12
    assert r["bpcer_at_apcer_1pct"] >= r["bpcer_at_apcer_5pct"]
    order = np.random.default_rng(0).permutation(len(y))
    q = M.evaluate_predictions(y[order], s[order], threshold=thr, attack_types=[types[i] for i in order])
    assert (q["auc"], q["hter"], q["iso_30107_3"]) == (r["auc"], r["hter"], iso)


@given(some, some, st.sampled_from(["eer", "bpcer", "apcer"]), st.sampled_from([0.01, 0.05, 0.3]))
def test_dev_threshold_keeps_its_promise(live, spoof, criterion, rate):
    y, s = stack(live, spoof)
    r = M.select_dev_threshold(y, s, criterion=criterion, target_rate=rate)
    apcer, bpcer = np.mean(np.array(spoof) < r["threshold"]), np.mean(np.array(live) >= r["threshold"])
    assert math.isfinite(r["threshold"])
    if criterion == "eer":
        assert r["dev_eer"] == pytest.approx((apcer + bpcer) / 2)
    elif criterion == "bpcer":
        assert bpcer <= rate + 1e-12 and r["dev_bpcer"] == pytest.approx(bpcer)
    else:
        assert apcer <= rate + 1e-12 and r["dev_live_tpr"] == pytest.approx(1 - bpcer)


@given(some, some)
def test_curves_match_the_report(live, spoof):
    y, s = stack(live, spoof)
    c = compute_roc_det_curves(y, s)
    assert np.all(np.diff(c["fpr"]) >= 0) and np.all(np.diff(c["tpr"]) >= 0)
    assert float(np.sum(np.diff(c["fpr"]) * (c["tpr"][1:] + c["tpr"][:-1]) / 2)) == pytest.approx(c["auc"], abs=1e-9)


def test_report_of_paired_differences_by_hand():
    r = M.paired_bootstrap_ci([0.9, 0.8, 0.7], [0.8, 0.8, 0.9])
    assert (r["n_pairs"], r["wins_a_over_b"], r["ties"]) == (3, 1, 1)
    assert (r["sd_a"], r["sd_b"]) == pytest.approx((0.1, math.sqrt(0.01 / 3)))
    one = M.paired_bootstrap_ci([0.9], [0.8])
    assert (one["sd_a"], one["sd_b"]) == (0.0, 0.0)
    y, s = [0, 0, 1, 1, 0, 1], [0.1, 0.6, 0.4, 0.9, 0.3, 0.7]
    same = M.paired_cluster_bootstrap_ci(y, [s, s], [s, s], n_boot=50)
    assert same["per_seed_diff"] == [0.0, 0.0] and same["wins_a_over_b"] == 0
    assert not next(v for k, v in same.items() if isinstance(v, bool))
    with pytest.raises(ValueError):
        M.paired_cluster_bootstrap_ci(y[:-1], [s], [s], n_boot=5)


def test_report_refuses_a_missing_class_and_skips_one_class_draws():
    for live, spoof in (([], [0.5]), ([0.5], [])):
        y, s = stack(live, spoof)
        for f in (M.roc_auc_exact, M.select_dev_threshold, M.evaluate_predictions, compute_roc_det_curves):
            with pytest.raises(ValueError):
                f(y, s)
        with pytest.raises(ValueError):
            M.bpcer_at_apcer(live, spoof, 0.05)
    r = M.paired_cluster_bootstrap_ci([0, 1], [[0.1, 0.9]], [[0.9, 0.1]], n_boot=200)
    assert 60 < r["n_boot_valid"] < 140 and r["sd_auc_a"] == 0.0  # half of the draws hold a single class
    assert M.tpr_at_fpr_strict(np.array([0.9]), np.array([0.1]), 0.0)["tpr"] == 1.0


def test_both_bootstrap_implementations_agree():
    fast = pull("lanes/nguyen/eval_nuaa_and_crossdata.py", "_roc_auc_rankdata", "fast_paired_cluster_bootstrap_ci")[1]
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 60)
    a, b = [[np.round(rng.random(60) * 0.6 + 0.3 * y, 2) for _ in range(3)] for _ in range(2)]
    slow, quick = M.paired_cluster_bootstrap_ci(y, a, b, n_boot=100, seed=5), fast(y, a, b, n_boot=100, seed=5)
    for k in set(slow) & set(quick):
        assert np.allclose(slow[k], quick[k], atol=1e-12), k


# ------------------------------------------------------------------ post-hoc
@given(some, some, st.integers(0, 10**6))
def test_weighted_auc_equals_repeated_items(live, spoof, seed):
    y, s = stack(live, spoof)
    w = np.random.default_rng(seed).integers(0, 3, len(y))
    yy, ss = np.repeat(y, w), np.repeat(s, w)
    got = core.auc_w(y, s, w)
    assert math.isnan(got) if len(set(yy.tolist())) < 2 else got == pytest.approx(M.roc_auc_exact(yy, ss), abs=1e-12)


@given(some, st.floats(0, 0.99))
def test_enrollment_threshold_keeps_bpcer(scores, q):
    assert np.mean(np.array(scores) >= core.enrollment_threshold(scores, q)) <= q + 1e-9


@given(st.integers(1, 8), st.integers(0, 50), st.lists(st.integers(0, 5), min_size=8, max_size=30))
def test_enrolled_people_are_never_evaluated(k, r, people):
    labels = [0] * len(people) + [1] * 5
    subjects = [f"p{i}" for i in people] + [f"p{i}" for i in range(5)]
    enroll, mask = core.draw_enrollment(labels, subjects, k, r)
    used = {subjects[i] for i in enroll}
    assert len(set(enroll.tolist())) == k and all(labels[i] == 0 for i in enroll)
    assert all(mask[i] == (labels[i] == 1 or subjects[i] not in used) for i in range(len(labels)))


def test_fusion_scores_against_hand_computed_values():
    # reference: mean 3, SD 2 for the classifier and mean 10, SD 4 for the distance
    ref_c, ref_u = [1.0, 5.0], [6.0, 14.0]
    assert core.zfuse([3.0, 7.0, 9.0], [10.0, 2.0, 22.0], ref_c, ref_u) == pytest.approx([0.0, (2 - 2) / 2, (3 + 3) / 2])
    assert core.rank_fuse([1.0, 0.0], [14.0, 9.0], ref_c, ref_u) == pytest.approx([(0.5 + 1.0) / 2, (0.0 + 0.5) / 2])
    assert core.logit([0.5, 0.2]) == pytest.approx([0.0, math.log(0.25)])
    assert np.all(np.isfinite(core.logit([0.0, 1.0])))
    assert core.subject_key("p--a--b_selfie", "unidata") == "unidata:a--b"
    with pytest.raises(ValueError):
        core.enrollment_threshold([0.1, 0.2], -0.5)
    kinds = ["live", core.ATTACK_TYPES[0], core.ATTACK_TYPES[1]]
    assert list(core.op_metrics([0, 1, 1], kinds, [0.1, 0.9, 0.2], 0.5, w=[1, 1, 0])["apcer"]) == kinds[1:2]
    x = np.random.default_rng(0).standard_normal((400, 3)) * [1, 2, 3]
    far = core.log_maha2(core.fit_gaussian(x), np.array([[4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.0]]))
    assert np.exp(far) == pytest.approx([16, 4, 16 / 9], rel=0.35)


@given(some, st.lists(prob, min_size=4, max_size=30), prob)
def test_posthoc_metrics_equal_the_main_module(live, spoof, thr):
    import analyze
    kinds = [core.ATTACK_TYPES[i % len(core.ATTACK_TYPES)] for i in range(max(len(spoof), len(core.ATTACK_TYPES)))]
    spoof = (spoof * len(kinds))[: len(kinds)]
    y, s = stack(live, spoof)
    types = np.array(["live"] * len(live) + kinds)
    want = M.evaluate_predictions(y, s, threshold=thr, attack_types=types)
    one, op, by = analyze.metrics_one(y, types, s, thr, np.ones(len(y))), core.op_metrics(y, types, s, thr), core.auc_by_type(y, types, s)
    iso = want["iso_30107_3"]
    assert one["auc"] == pytest.approx(want["auc"]) and by["pooled"] == pytest.approx(want["auc"])
    assert (one["bpcer"], op["bpcer"]) == pytest.approx((iso["bpcer"],) * 2)
    assert (one["worst_apcer"], op["worst_apcer"]) == pytest.approx((iso["worst_case_apcer"],) * 2)
    assert (one["acer"], op["acer"]) == pytest.approx((iso["iso_acer"],) * 2)
    for t in core.ATTACK_TYPES:
        assert one[f"auc_{t}"] == pytest.approx(want["per_attack_auc"][t]) and by[t] == pytest.approx(want["per_attack_auc"][t])
        assert op["apcer"][t] == pytest.approx(iso["per_attack_apcer"][t])


# ------------------------------------------------------------------ data
folders = st.sampled_from(["BonaFide", "PAs/PrintAttack", "PAs/Webcam_ReplayAttack", "PAs/Ipad_ReplayAttack"])


@given(st.lists(st.tuples(folders, st.integers(0, 40)), min_size=1, max_size=80, unique=True), st.integers(0, 5))
def test_splits_never_share_a_person_and_lose_nothing(files, seed):
    recs = [D.parse_member_metadata(f"SynthASpoof/{d}/img{i:03d}.png") for d, i in files]
    assert all(r is not None and r.label == int("PAs" in r.member) for r in recs)
    for parts in (D.split_by_identity(recs, seed=seed), D.split_train_dev_test_by_identity(recs, seed=seed)):
        ids = [{r.identity_id for r in p} for p in parts]
        assert all(ids[i].isdisjoint(ids[j]) for i in range(len(ids)) for j in range(i))
        assert sorted(r.member for p in parts for r in p) == sorted(r.member for r in recs)
    w = D.compute_species_balanced_weights(recs)
    if {r.label for r in recs} == {0, 1}:
        assert w[[r.label == 0 for r in recs]].sum() == pytest.approx(0.5) and w.sum() == pytest.approx(1)


side, coord = st.integers(16, 200), st.integers(-60, 260)


@given(side, side, coord, coord, st.integers(1, 200), st.integers(1, 200))
def test_crops_stay_inside_the_image(h, w, x, y, bw, bh):
    img = np.zeros((h, w, 3), np.uint8)
    face = D.crop_face_square(img, [x, y, x + bw, y + bh])
    assert face.size > 0 and face.shape[0] <= h and face.shape[1] <= w
    pad = int(0.25 * max(h, w))
    old = infer._boxes
    infer._boxes = lambda frame, det: [(x + pad, y + pad, bw, bh)]
    try:
        face, box, tight = infer.crop_with_face_box(img, None)
    finally:
        infer._boxes = old
    if face is not None:
        a, b, c, d = box
        assert 0 <= a < c <= w and 0 <= b < d <= h and face.shape[:2] == (d - b, c - a)


# ------------------------------------------------------------------ face matching
@given(st.integers(1, 12), st.integers(0, 10**6), st.floats(-1, 1))
def test_identification_is_the_best_of_all_verifications(n, seed, thr):
    rng = np.random.default_rng(seed)
    g = verify.Gallery()
    for i in range(n):
        for _ in range(int(rng.integers(1, 4))):
            g.enroll(f"p{i}", rng.standard_normal(verify.EMB_DIM))
    probe = rng.standard_normal(verify.EMB_DIM)
    names, mat = g.matrix()
    out = verify.identify_1toN(probe, names, mat, thr, top_k=n)
    cos = {m: verify.verify_1to1(probe, g.template(m), thr)["cosine"] for m in names}
    assert out["candidates"][0]["cosine"] == pytest.approx(max(cos.values()), abs=2e-4)
    assert sorted(c["name"] for c in out["candidates"]) == names
    assert out["accept"] == (out["identity"] is not None)


def test_crop_for_the_embedder_by_hand():
    img = np.arange(100 * 200, dtype=np.int64).reshape(100, 200)
    crop = verify.face_for_embedding(img, (60, 30, 100, 70), margin=0.25)
    assert crop.shape == (60, 60) and crop[0, 0] == img[20, 50] and crop[-1, -1] == img[79, 109]
    crop = verify.face_for_embedding(img, (0, 5, 190, 95), margin=0.5)
    assert crop.shape == img.shape
    for tiny in ((10, 10, 13, 60), (10, 10, 60, 13)):
        assert verify.face_for_embedding(img, tiny, margin=0.1).shape == img.shape
    assert verify.face_for_embedding(img, None).shape == img.shape


def test_match_log_is_one_json_object_per_line(tmp_path):
    g = verify.Gallery(tmp_path)
    for name in ("Đào Minh", "An"):
        g.append_log({"claimed": name})
    lines = (tmp_path / "match_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["claimed"] for x in lines] == ["Đào Minh", "An"]
    assert (tmp_path / ".gitignore").read_text(encoding="utf-8").splitlines()[-1] == "*"


# ------------------------------------------------------------------ demo server fuzzing
@pytest.fixture(scope="module")
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import test_verify as T
    c = T.TestClient(T.server.create_app(T.FakePAD().eval(), "cpu", warmup=False, embedder=T.FakeEmbedder()),
                     raise_server_exceptions=False)
    c.good, c.attack = T._image(T._identity(1), noise_seed=1), T._image(T._identity(1), noise_seed=1, attack=True)
    return c


number = st.one_of(st.floats().map(str), st.floats(0, 1).map(str), st.text(max_size=6))
word = st.one_of(st.text(max_size=45), st.sampled_from(["An", " An ", "../x", "Đào Minh", "a\x00b"]))


@given(url=st.sampled_from(["predict", "enroll", "verify", "identify"]), blob=st.sampled_from(["good", "attack", "raw", "cut"]),
       raw=st.binary(max_size=60), name=word, thr=number, mthr=number, cropped=st.sampled_from(["0", "1", "x"]), top=st.integers())
def test_server_never_crashes_and_never_lets_an_attack_in(client, url, blob, raw, name, thr, mthr, cropped, top):
    img = {"good": client.good, "attack": client.attack, "raw": raw, "cut": client.good[: len(client.good) // 2]}[blob]
    r = client.post(f"/api/{url}", files={"image": ("x.png", img, "image/png")},
                    data={"name": name, "threshold": thr, "match_threshold": mthr, "cropped": cropped, "top_k": str(top)})
    assert r.status_code < 500, r.text[:200]
    if blob == "attack" and r.status_code == 200 and r.json().get("pad"):
        assert r.json()["decision"] == "reject"  # the fake model gives this image a score of exactly 1.0
