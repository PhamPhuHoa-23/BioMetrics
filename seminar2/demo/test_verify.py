"""Tests for the enroll / verify / identify stage behind the PAD gate (no real faces anywhere).

Images are random textures; the PAD model and the face embedder are small fakes, so the
tests check the decision logic, the API contract and graceful degradation, not accuracy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
sys.path.insert(0, str(DEMO / "web"))
import server  # noqa: E402
import verify  # noqa: E402


class FakePAD(torch.nn.Module):
    """Spoof logit grows with (mean red - mean blue): a red cast marks an 'attack' image."""

    def forward(self, x):
        d = x[:, 0].mean(dim=(-2, -1)) - x[:, 2].mean(dim=(-2, -1))  # RGB order inside infer.spoof_prob
        return {"cls_out": torch.stack([torch.zeros_like(d), 20.0 * d], dim=1)}


class FakeEmbedder:
    """Deterministic 512-d embedding of the 8x8 colour layout (per-channel mean removed)."""

    name = "fake"

    def __init__(self) -> None:
        self.proj = np.random.default_rng(0).standard_normal((192, verify.EMB_DIM)).astype(np.float32)

    def embed(self, face_bgr):
        small = cv2.resize(face_bgr, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        small -= small.mean(axis=(0, 1), keepdims=True)
        return verify.l2_normalize(small.reshape(-1) @ self.proj)


def _identity(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (8, 8, 3)).astype(np.float32)


def _image(base: np.ndarray, *, noise_seed: int, attack: bool = False) -> bytes:
    rng = np.random.default_rng(noise_seed)
    img = cv2.resize(base, (128, 128), interpolation=cv2.INTER_NEAREST) + rng.normal(0, 6, (128, 128, 3))
    img = 0.6 * img
    img[..., 0] += 60.0  # blue lift: PAD says live
    if attack:
        img[..., 2] += 140.0  # red cast: PAD says attack
    ok, buf = cv2.imencode(".png", np.clip(img, 0, 255).astype(np.uint8))
    assert ok
    return buf.tobytes()


def _post(client, url, img: bytes, **form):
    data = {"cropped": "1", **{k: str(v) for k, v in form.items()}}
    return client.post(url, files={"image": ("x.png", img, "image/png")}, data=data)


@pytest.fixture()
def client():
    app = server.create_app(FakePAD().eval(), "cpu", warmup=False, embedder=FakeEmbedder())
    return TestClient(app)


def test_cosine_verify_and_identify_units():
    rng = np.random.default_rng(1)
    a = verify.l2_normalize(rng.standard_normal(verify.EMB_DIM))
    b = verify.l2_normalize(a + 0.01 * rng.standard_normal(verify.EMB_DIM))
    c = verify.l2_normalize(rng.standard_normal(verify.EMB_DIM))
    assert verify.verify_1to1(b, a, 0.7)["accept"] is True
    assert verify.verify_1to1(c, a, 0.7)["accept"] is False
    res = verify.identify_1toN(b, ["alice", "carol"], np.stack([a, c]), 0.7, top_k=2)
    assert res["identity"] == "alice" and res["comparisons"] == 2
    assert res["candidates"][0]["cosine"] >= res["candidates"][1]["cosine"]
    assert verify.identify_1toN(b, [], np.zeros((0, verify.EMB_DIM)), 0.7)["accept"] is False
    assert verify.Gallery.template_bytes() == 2048


def test_gallery_template_is_mean_and_persists_with_self_gitignore(tmp_path):
    g = verify.Gallery(tmp_path / "gal")
    e1 = verify.l2_normalize(np.r_[1.0, np.zeros(verify.EMB_DIM - 1)])
    e2 = verify.l2_normalize(np.r_[0.0, 1.0, np.zeros(verify.EMB_DIM - 2)])
    g.enroll("alice", e1)
    assert g.enroll("alice", e2)["n_samples"] == 2
    t = g.template("alice")
    assert np.isclose(np.linalg.norm(t), 1.0) and np.isclose(t[0], t[1])
    assert (tmp_path / "gal" / ".gitignore").read_text(encoding="utf-8").strip().endswith("*")
    g2 = verify.Gallery(tmp_path / "gal")  # reload from disk
    assert g2.entries() == [{"name": "alice", "n_samples": 2}]
    with pytest.raises(ValueError):
        g.enroll("../etc/passwd", e1)


def test_enroll_genuine_impostor_and_pad_gate(client):
    alice, bob = _identity(10), _identity(20)
    r = _post(client, "/api/enroll", _image(alice, noise_seed=1), name="alice")
    assert r.status_code == 200 and r.json()["enrolled"] is True, r.text
    assert r.json()["template_bytes"] == 2048
    assert _post(client, "/api/enroll", _image(bob, noise_seed=2), name="bob").json()["enrolled"] is True

    # genuine pair: another capture of alice
    g = _post(client, "/api/verify", _image(alice, noise_seed=3), name="alice").json()
    assert g["pad"]["label"] == "live"
    assert g["decision"] == "accept" and g["cosine"] >= g["match_threshold"], g
    assert g["match_us"] >= 0 and g["comparisons"] == 1

    # impostor pair: bob claims to be alice
    imp = _post(client, "/api/verify", _image(bob, noise_seed=4), name="alice").json()
    assert imp["decision"] == "reject" and imp["reason"] == "below_match_threshold", imp

    # presentation attack of alice: rejected by PAD before any comparison
    atk = _post(client, "/api/verify", _image(alice, noise_seed=5, attack=True), name="alice").json()
    assert atk["pad"]["label"] == "spoof"
    assert atk["decision"] == "reject" and atk["reason"] == "pad_attack" and "cosine" not in atk

    # a spoof cannot be enrolled either
    e_atk = _post(client, "/api/enroll", _image(bob, noise_seed=6, attack=True), name="mallory").json()
    assert e_atk["enrolled"] is False and e_atk["reason"] == "pad_attack"

    # the operator threshold is per request: an absurd threshold turns the genuine accept into a reject
    strict = _post(client, "/api/verify", _image(alice, noise_seed=3), name="alice", match_threshold=1.01).json()
    assert strict["decision"] == "reject"


def test_identify_1toN_logs_cost(client):
    for i, nm in enumerate(["alice", "bob", "carol"]):
        _post(client, "/api/enroll", _image(_identity(100 + i), noise_seed=i), name=nm)
    info = client.get("/api/gallery").json()
    assert info["enabled"] is True and len(info["entries"]) == 3 and info["template_bytes"] == 2048
    assert "DeepFace" in info["threshold_source"]
    res = _post(client, "/api/identify", _image(_identity(101), noise_seed=9)).json()
    assert res["identity"] == "bob" and res["comparisons"] == 3
    assert "us_per_comparison" in res and res["candidates"][0]["name"] == "bob"
    unknown = _post(client, "/api/identify", _image(_identity(999), noise_seed=9)).json()
    assert unknown["decision"] == "reject" and unknown["reason"] == "unknown_identity"
    assert client.delete("/api/gallery/bob").status_code == 200
    assert [e["name"] for e in client.get("/api/gallery").json()["entries"]] == ["alice", "carol"]
    assert client.post("/api/gallery/clear").json()["entries"] == []


def test_verify_unknown_name_is_404(client):
    r = _post(client, "/api/verify", _image(_identity(1), noise_seed=1), name="nobody")
    assert r.status_code == 404


def test_degrades_gracefully_without_facenet(monkeypatch):
    monkeypatch.setattr(verify, "try_load_embedder", lambda device="cpu": (None, "facenet-pytorch is not installed"))
    monkeypatch.setattr(server, "_facenet_installed", lambda: False)
    app = server.create_app(FakePAD().eval(), "cpu", warmup=False, embedder="auto")
    c = TestClient(app)
    assert c.get("/api/gallery").json()["enabled"] is False
    r = _post(c, "/api/enroll", _image(_identity(1), noise_seed=1), name="alice")
    assert r.status_code == 503 and "facenet" in r.json()["error"]
    # PAD-only prediction keeps working
    p = _post(c, "/api/predict", _image(_identity(1), noise_seed=1), threshold=0.5)
    assert p.status_code == 200 and p.json()["found"] is True


def test_no_verify_flag_disables_stage():
    c = TestClient(server.create_app(FakePAD().eval(), "cpu", warmup=False, embedder=None))
    assert c.get("/api/gallery").json()["enabled"] is False
    r = _post(c, "/api/enroll", _image(_identity(1), noise_seed=1), name="alice")
    assert r.status_code == 503


def test_benchmark_1toN_small():
    rows = verify.benchmark_1toN([4, 64], repeats=2)
    assert [r["n_templates"] for r in rows] == [4, 64]
    assert rows[1]["gallery_bytes"] == 64 * 2048
