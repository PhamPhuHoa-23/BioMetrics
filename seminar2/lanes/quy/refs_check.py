"""Q4: check every entry of seminar2/report/refs.tex against an authoritative record.

  DOI    -> Crossref record (api.crossref.org): title, first author, year, pages, venue
  arXiv  -> arXiv export API: title, first author
  URL    -> HTTP status after redirects
Prints a table and writes refs_check.json next to this script. Standard library only.

  python refs_check.py [--refs seminar2/report/refs.tex]
"""
import argparse
import difflib
import json
import os
import re
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
UA = {"User-Agent": "refs-check/1.0 (student report reference check)"}


def get(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.geturl(), r.read()


def norm(s):
    s = re.sub(r"\\[a-zA-Z]+|[{}`'\"\\]|--", " ", s)
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).split()


def sim(a, b):
    return round(difflib.SequenceMatcher(None, " ".join(norm(a)), " ".join(norm(b))).ratio(), 3)


def entries(path):
    text = open(path, encoding="utf-8").read()
    for key, body in re.findall(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem|\Z)", text, re.S):
        body = " ".join(body.split())
        title = re.search(r"``(.+?),?''", body)
        yield {"key": key, "text": body,
               "title": title.group(1) if title else re.sub(r"\\emph\{(.+?)\}.*", r"\1", body),
               "doi": (re.search(r"doi: (\S+?)\.?$", body) or [None, None])[1],
               "url": (re.search(r"\\url\{(.+?)\}", body) or [None, None])[1],
               "arxiv": (re.search(r"arXiv:(\d{4}\.\d{4,5})", body) or [None, None])[1],
               "pages": (re.search(r"pp\. (\d+)--(\d+)", body) or [None])[0],
               "year": (re.findall(r"\b(19|20)(\d\d)\b", body) or [None])[-1]}


def check(e):
    out = {"key": e["key"], "source": None, "ok": None, "notes": []}
    if e["doi"]:
        doi = e["doi"].replace("\\_", "_")
        try:
            _, _, raw = get(f"https://api.crossref.org/works/{doi}")
            m = json.loads(raw)["message"]
        except Exception as x:  # noqa: BLE001
            out.update(source="crossref", ok=False, notes=[f"DOI not found on Crossref: {x}"])
            return out
        t = (m.get("title") or [""])[0]
        first = (m.get("author") or [{}])[0].get("family", "")
        year = str((m.get("issued", {}).get("date-parts") or [[None]])[0][0])
        page = m.get("page", "")
        out.update(source="crossref", record={"title": t, "first_author": first, "year": year, "pages": page,
                                              "venue": (m.get("container-title") or [""])[0]})
        out["title_similarity"] = sim(e["title"], t)
        ours_pages = e["pages"].replace("pp. ", "").replace("--", "-") if e["pages"] else ""
        if out["title_similarity"] < 0.9:
            out["notes"].append("title differs")
        if first and first.lower() not in e["text"].lower():
            out["notes"].append(f"first author {first} not in entry")
        if year and year not in e["text"]:
            out["notes"].append(f"year {year} not in entry")
        if page and ours_pages and page != ours_pages:
            out["notes"].append(f"pages: entry {ours_pages}, record {page}")
        out["ok"] = not out["notes"]
    elif e["arxiv"]:
        _, _, raw = get(f"http://export.arxiv.org/api/query?id_list={e['arxiv']}")
        ns = {"a": "http://www.w3.org/2005/Atom"}
        ent = ET.fromstring(raw).find("a:entry", ns)
        t = " ".join(ent.find("a:title", ns).text.split())
        first = ent.find("a:author/a:name", ns).text.split()[-1]
        out.update(source="arxiv", record={"title": t, "first_author": first},
                   title_similarity=sim(e["title"], t))
        out["ok"] = out["title_similarity"] >= 0.9 and first.lower() in e["text"].lower()
    if e["url"]:
        try:
            st, final, raw = get(e["url"])
            out["url"] = {"status": st, "final": final, "bytes": len(raw)}
            out["ok"] = (out["ok"] is not False) and st == 200
        except Exception as x:  # noqa: BLE001
            out["url"] = {"error": str(x)}
            out["ok"] = False
    if not (e["doi"] or e["arxiv"] or e["url"]):
        out["notes"].append("no DOI, arXiv id or URL")
        out["ok"] = False
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default=os.path.join(REPO, "seminar2", "report", "refs.tex"))
    a = ap.parse_args()
    res = [check(e) for e in entries(a.refs)]
    json.dump(res, open(os.path.join(HERE, "refs_check.json"), "w"), indent=1, ensure_ascii=False)
    for r in res:
        rec = r.get("record", {})
        print(f"{r['key']:22} {str(r['ok']):5} {r['source'] or '-':8} sim={r.get('title_similarity', '-')} "
              f"pages={rec.get('pages', '-')} url={r.get('url', {}).get('status', r.get('url', {}).get('error', '-'))} "
              f"{'; '.join(r['notes'])}")
