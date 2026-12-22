"""Choose, before recording, the NUAA images for scene 5 of the video (enrollment, genuine, impostor, one error).

Runs the LiveCheck server exactly as the video does (seminar2/demo/run_demo.py, default checkpoint
v1_fsl_best_s2022.bin, PAD threshold 0.057, cosine threshold 0.70) and calls the same API the web page calls,
with the raw image files, so every number found here is the number the page will show.

People: the three NUAA subjects that have live images in both splits (0004, 0006, 0007; Q1).
Enroll each with 2 live images of session 01/02 (train list); probe with session 03 (test list):
  genuine   live probe of P claiming P
  impostor  live probe of P claiming another enrolled person
  attack    photo (imposter list) of P claiming P
Writes samples.json (file names and API answers only, no image) and pick_log.json (every call).
Built by build_video_kernel.py --task pick (CPU kernel).
"""
import random

PEOPLE = ["0004", "0006", "0007"]
N_PROBE = 12
rng = random.Random(2022)


def lists(root):
    out = {}
    for c in ("client", "imposter"):
        for s in ("train", "test"):
            with open(f"{root}/{c}_{s}_face.txt", encoding="latin-1") as f:
                rel = [l.split()[0].replace("\\", "/") for l in f if l.strip()]
            sub = "ClientFace" if c == "client" else "ImposterFace"
            out[(c, s)] = [(r.split("/")[0], f"{root}/{sub}/{r}", r) for r in rel]
    return out


def main():
    deps()  # noqa: F821
    prepare_repo()  # noqa: F821
    root = fetch_nuaa()  # noqa: F821
    srv, gallery = start_demo("cpu")  # noqa: F821
    L = lists(root)
    calls = []

    def call(path, fields, img):
        st, js = post(path, fields, img[1])  # noqa: F821
        row = {"api": path, **fields, "file": img[2], "status": st,
               **{k: js.get(k) for k in ("decision", "reason", "cosine", "identity", "n_samples")},
               "spoof_prob": (js.get("pad") or {}).get("spoof_prob")}
        calls.append(row)
        return row

    # enrollment: walk the person's train images in a fixed order until two pass PAD
    enrolled, enroll_rejected = {}, []
    for p in PEOPLE:
        imgs = [x for x in L[("client", "train")] if x[0] == p]
        rng.shuffle(imgs)
        enrolled[p] = []
        for img in imgs:
            r = call("enroll", {"name": f"nguoi_{p}"}, img)
            (enrolled[p] if r["decision"] == "enrolled" else enroll_rejected).append(r)
            if len(enrolled[p]) == 2:
                break

    probes = {}
    for p in PEOPLE:
        live = [x for x in L[("client", "test")] if x[0] == p]
        photo = [x for x in L[("imposter", "test")] if x[0] == p]
        probes[p] = {"live": rng.sample(live, min(N_PROBE, len(live))), "photo": rng.sample(photo, min(N_PROBE, len(photo)))}

    res = {"genuine": [], "impostor": [], "attack": []}
    for p in PEOPLE:
        others = [q for q in PEOPLE if q != p]
        for img in probes[p]["live"]:
            res["genuine"].append(call("verify", {"name": f"nguoi_{p}"}, img))
            res["impostor"].append(call("verify", {"name": f"nguoi_{rng.choice(others)}"}, img))
        for img in probes[p]["photo"]:
            res["attack"].append(call("verify", {"name": f"nguoi_{p}"}, img))

    def best(rows, key):
        rows = [r for r in rows if r["status"] == 200 and r.get("cosine") is not None]
        return max(rows, key=key) if rows else None

    sel = {
        "genuine_accept": best([r for r in res["genuine"] if r["decision"] == "accept"],
                               lambda r: r["cosine"] - 2 * r["spoof_prob"]),
        "impostor_reject": best([r for r in res["impostor"] if r["reason"] == "below_match_threshold"],
                                lambda r: -r["cosine"]),
    }
    errors = [
        ("attack_accepted", [r for r in res["attack"] if r["decision"] == "accept"], lambda r: r["cosine"]),
        ("live_blocked_by_pad", [r for r in res["genuine"] if r["reason"] == "pad_attack"], lambda r: -r["spoof_prob"]),
        ("genuine_below_match", [r for r in res["genuine"] if r["reason"] == "below_match_threshold"], lambda r: r["cosine"]),
        ("impostor_accepted", [r for r in res["impostor"] if r["decision"] == "accept"], lambda r: r["cosine"]),
    ]
    for kind, rows, key in errors:
        if rows:
            sel["error"] = {"kind": kind, **max(rows, key=key)}
            break

    def rate(rows, cond):
        return {"n": len(rows), "k": sum(cond(r) for r in rows)}

    summary = {
        "pad_threshold": 0.057,  # DEFAULT_THR in seminar2/demo/web/server.py, the form does not override it "match_threshold": gallery.get("match_threshold"),
        "enroll_rejected_by_pad": len(enroll_rejected),
        "genuine_accepted": rate(res["genuine"], lambda r: r["decision"] == "accept"),
        "genuine_blocked_by_pad": rate(res["genuine"], lambda r: r["reason"] == "pad_attack"),
        "impostor_accepted": rate(res["impostor"], lambda r: r["decision"] == "accept"),
        "attack_accepted": rate(res["attack"], lambda r: r["decision"] == "accept"),
        "attack_blocked_by_pad": rate(res["attack"], lambda r: r["reason"] == "pad_attack"),
    }
    out = {"enrolled": {p: [r["file"] for r in v] for p, v in enrolled.items()}, "selected": sel, "summary": summary}
    json.dump(out, open(f"{W}/samples.json", "w"), indent=1)  # noqa: F821
    json.dump(calls, open(f"{W}/pick_log.json", "w"), indent=1)  # noqa: F821
    print(json.dumps(out, indent=1))
    srv.terminate()


main()
