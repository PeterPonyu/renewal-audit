"""Counts what public projects do with the score threshold when they replace their object detector.

    python -m reproduce.projects [--since 2026-01-01] [--until 2026-06-30] [--leave-out FILE] [--out FILE.csv]

Searches the public commits whose message names a detector with the word switch or upgrade, and applies the rules of projects_rule.py. For
half a year this takes about a quarter of an hour. It needs the command line tool of GitHub, signed in. No names or messages of people are
kept. --leave-out names a file with repositories to skip, one per line."""

import argparse, csv, json, subprocess, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from reproduce.projects_rule import says_so, swaps, thresholds, touched

SIZES = {
    "yolov5": "nsm",
    "yolov8": "nsmlx",
    "yolov10": "ns",
    "yolo11": "nsmlx",
    "yolov11": "nsm",
    "yolo12": "nsm",
    "yolo26": "nsmlx",
}
DETECTORS = [f + s for f, sizes in SIZES.items() for s in sizes] + ["rt-detr", "rtdetr", "rf-detr", "rfdetr"]


def github(*args, limit=None):
    """The answer of the GitHub tool, or None if there is none."""
    for wait in (5, 15, 100):
        p = subprocess.run(["gh", "api", *args], capture_output=True)
        if p.returncode == 0:
            return p.stdout[:limit] if limit else p.stdout
        if not any(w in p.stderr.lower() for w in (b"rate limit", b"timeout", b"502", b"503", b"eof")):
            return None
        time.sleep(wait)


def search(query, page=1):
    b = github(
        "-X",
        "GET",
        "search/commits",
        "-f",
        f"q={query} is:public",
        "-f",
        "per_page=100",
        "-f",
        f"page={page}",
    )
    return json.loads(b) if b else {"total_count": 0, "items": []}


def sizes(commits):
    """Parent, number of files and of changed lines for (repository, hash), twenty at a time."""
    out = {}
    for i in range(0, len(commits), 20):
        part = commits[i : i + 20]
        q = "".join(
            f'r{j}:repository(owner:"{r.split("/")[0]}",name:"{r.split("/")[1]}"){{object(oid:"{h}"){{... on Commit{{changedFilesIfAvailable additions deletions committedDate parents(first:2){{nodes{{oid}}}}}}}}}}'
            for j, (r, h) in enumerate(part)
        )
        d = json.loads(github("graphql", "-f", "query=query{" + q + "}") or "{}").get("data") or {}
        for j, k in enumerate(part):
            o = (d.get(f"r{j}") or {}).get("object")
            if o:
                out[k] = dict(
                    files=o["changedFilesIfAvailable"] or 999,
                    lines=o["additions"] + o["deletions"],
                    date=o["committedDate"][:10],
                    parents=[n["oid"] for n in o["parents"]["nodes"]],
                )
    return out


def answer(repository, commit, parent):
    """The program's answer for one commit: the replaced detector and whether its threshold stays, or None if no detector is replaced."""
    b = github(
        "-H", "Accept: application/vnd.github.diff", f"repos/{repository}/commits/{commit}", limit=400_000
    )
    diff = (b or b"").decode(errors="replace")
    found = swaps(diff)
    if not found:
        return None
    before = []
    for path in list(dict.fromkeys(w[0] for w in found))[:8]:
        t = github(
            "-H", "Accept: application/vnd.github.raw", f"repos/{repository}/contents/{path}?ref={parent}"
        )
        before += thresholds((t or b"").decode(errors="replace"), path)
    gone, came = (Counter({v: n for v, n in c.items()}) for c in map(values, touched(diff)))
    return dict(
        old=found[0][1],
        new=found[0][2],
        thresholds=" ".join(f"{v:g}" for v in sorted({v for _, v in before})),
        program="none" if not before else "kept" if gone == came else "changed",
    )


def values(counts):
    out = Counter()
    for (_, _, v), n in counts.items():
        out[v] += n
    return out


def collect(a):
    skip = set(a.leave_out.read_text().split()) if a.leave_out else set()
    found = {}
    for word in ("switch", "upgrade"):
        for name in DETECTORS:
            page = 1
            while True:
                d = search(f"{word} {name} committer-date:{a.since}..{a.until}", page)
                time.sleep(5)
                for x in d["items"]:
                    r = x["repository"]
                    if (
                        not r["fork"]
                        and r["full_name"] not in skip
                        and says_so(x["commit"]["message"][:1500])
                    ):
                        found[x["sha"], r["full_name"]] = x["commit"]["committer"]["date"]
                if page * 100 >= min(d["total_count"], 1000):
                    break
                page += 1
    once = {}
    for (h, r), day in sorted(found.items(), key=lambda k: (k[1], k[0][1])):
        once.setdefault(h, (r, h))
    meta = sizes(list(once.values()))
    fit = [
        k
        for k in once.values()
        if k in meta and len(meta[k]["parents"]) == 1 and meta[k]["files"] <= 20 and meta[k]["lines"] <= 1000
    ]
    with ThreadPoolExecutor(5) as pool:
        got = list(pool.map(lambda k: answer(*k, meta[k]["parents"][0]), fit))
    first = {}
    for (r, h), x in zip(fit, got):
        if x:
            first.setdefault(r, dict(commit=h, date=meta[r, h]["date"], **x))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, ["commit", "date", "old", "new", "thresholds", "program"])
        w.writeheader()
        w.writerows(first.values())
    n = Counter(x["program"] for x in first.values())
    print(
        f"{len(once)} commits, {len(fit)} small enough, {len(first)} projects: threshold unchanged in {n['kept']}, changed in {n['changed']}, none stated in {n['none']}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        prog="python -m reproduce.projects",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--since", default="2026-01-01")
    p.add_argument("--until", default="2026-06-30")
    p.add_argument("--leave-out", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/updates.csv"))
    collect(p.parse_args())
