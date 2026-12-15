#!/usr/bin/env python3
"""Pick a Muser text query by measuring it, not by guessing.

Wording that works for one embedding model does not carry to the next, so a query is only as
good as its last test against the live index. A probe file holds what "good" means for one
search need: images that should come back (want), images that should not (avoid), and the
candidate queries. This script runs every candidate against the running service, scores it on
those labelled images, and prints the winners as links that open Muser with the search run.

    python3 scripts/query_tune.py probes/flat-stained-glass.json            # score candidates
    python3 scripts/query_tune.py probes/x.json --sheet /tmp/x.jpg          # + contact sheet of unlabelled top hits
    python3 scripts/query_tune.py probes/x.json --add "new query, -negative"  # try more wordings

Probe file: {"need": "...", "want": ["path or filename fragment", ...], "avoid": [...],
             "candidates": ["query", ...]}.  Results are written back under "runs" with the model
name and date, so a rerun after a model change shows at once whether the old winner still wins.

Score = average precision over the labelled images in the top K (wanted = hit, avoided = miss),
times the share of wanted images found. Unlabelled hits are ignored by the score and listed, so
you can look at them (--sheet), label them into the probe, and run again. Stdlib only, except
--sheet, which needs opencv.
"""
import argparse, datetime, json, sys, urllib.parse, urllib.request

BASE = "http://127.0.0.1:7777"


def get(path, **params):
    url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def link(q, match="blend"):
    return f"{BASE}/?q={urllib.parse.quote(q)}" + ("&match=all" if match == "all" else "")


def label(path, want, avoid):
    if any(f in path for f in want):
        return 1
    if any(f in path for f in avoid):
        return 0
    return None


def score(paths, want, avoid):
    hits = seen = 0
    ap = 0.0
    found = set()
    for p in paths:
        lab = label(p, want, avoid)
        if lab is None:
            continue
        seen += 1
        if lab:
            hits += 1
            ap += hits / seen
            found.update(f for f in want if f in p)
    recall = len(found) / max(1, len(want))
    return (ap / hits if hits else 0.0) * recall, recall, sum(1 for p in paths if label(p, want, avoid) == 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe")
    ap.add_argument("--k", type=int, default=40, help="how deep to look (default 40)")
    ap.add_argument("--add", action="append", default=[], help="extra candidate query (repeatable); saved into the probe")
    ap.add_argument("--sheet", help="write a contact sheet (jpg) of the best query's unlabelled top hits")
    a = ap.parse_args()

    probe = json.load(open(a.probe))
    want, avoid = probe.get("want", []), probe.get("avoid", [])
    cands = list(dict.fromkeys(probe.get("candidates", []) + a.add))
    if not want or not cands:
        sys.exit("probe needs at least one 'want' image and one candidate query")
    try:
        model = get("/api/status")["model"]
    except Exception as e:
        sys.exit(f"Muser is not answering on {BASE} ({e}). Start it: cd ~/dev/Muser && uv run muser serve")

    rows = []
    for q in cands:
        # a query with several positive concepts can be blended (one summed vector) or required
        # all at once (match=all); which wins depends on the need, so both are measured
        several = sum(1 for c in q.split(",") if c.strip() and not c.strip().startswith("-")) > 1
        for match in (["blend", "all"] if several else ["blend"]):
            paths = [r["path"] for r in get("/api/search", q=q, k=a.k, match=match).get("results", [])]
            s, recall, bad = score(paths, want, avoid)
            rows.append({"query": q, "match": match, "score": round(s, 3), "recall": round(recall, 2), "avoided_in_top": bad,
                         "unlabelled_top12": [p for p in paths[:12] if label(p, want, avoid) is None]})
    rows.sort(key=lambda r: -r["score"])

    print(f"need: {probe.get('need', '')}\nmodel: {model} · top {a.k} · {len(want)} wanted, {len(avoid)} avoided images\n")
    print("score  found  avoided  unlabelled/12  query")
    for r in rows:
        print(f"{r['score']:.3f}  {r['recall']:>4.0%}  {r['avoided_in_top']:>7}  {len(r['unlabelled_top12']):>13}  {r['query']}" + ("   [match all]" if r["match"] == "all" else ""))
    best = rows[0]
    print(f"\nbest: [{best['query']}]({link(best['query'], best['match'])})" + (" (match all)" if best["match"] == "all" else ""))
    if best["unlabelled_top12"]:
        print("unlabelled in its top 12 (look at them, then add each to 'want' or 'avoid'):")
        for p in best["unlabelled_top12"]:
            print("  ", p)

    probe["candidates"] = cands
    probe.setdefault("runs", []).append({"date": datetime.date.today().isoformat(), "model": model, "k": a.k,
                                         "best": best["query"], "best_match": best["match"], "best_score": best["score"],
                                         "scores": {r["query"] + (" [match all]" if r["match"] == "all" else ""): r["score"] for r in rows}})
    probe["runs"] = probe["runs"][-10:]
    json.dump(probe, open(a.probe, "w"), indent=1, ensure_ascii=False)

    if a.sheet and best["unlabelled_top12"]:
        import cv2, numpy as np  # noqa: E401
        tiles = []
        for i, p in enumerate(best["unlabelled_top12"]):
            raw = urllib.request.urlopen(f"{BASE}/api/thumb?{urllib.parse.urlencode({'path': p, 'size': 280})}", timeout=60).read()
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            im = cv2.resize(im, (int(im.shape[1] * 220 / im.shape[0]), 220))
            cv2.putText(im, str(i + 1), (6, 26), 0, 0.8, (0, 255, 255), 2)
            tiles.append(im)
        if tiles:
            cv2.imwrite(a.sheet, np.hstack(tiles))
            print("sheet:", a.sheet, "(numbers match the list above)")


if __name__ == "__main__":
    main()
