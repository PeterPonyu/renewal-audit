"""Chooses the threshold of every new detector by every rule and counts how often both limits hold, from the shares of errors.

    python -m reproduce.rules [--data source_data] [--out FOLDER]

A split divides the images into tuning images, images for the certificate, and the images of the place where the new detector works.
For every pair of an old and a new detector, a rule names one threshold per split. The guarantee is kept if both shares of errors of the
new detector are at most 25% on the images of the place, at the matching tolerance of the old certificate. Prints the mean over all
upgrades, pairs whose new detector has the higher AP50, and compares every pair with the values in pairs_*.csv."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from renewal_audit import middle_of_window

# Every set with its file of shares and the file that holds the stored means. The first four use the same 95 detectors.
SETS = {
    "coco": ("coco", "sets.json"),
    "toyolo": ("coco", "sets.json"),
    "withinyolo": ("coco", "sets_yolo.json"),
    "fromyolo": ("coco", "sets_yolo.json"),
    "bdd": ("bdd", "sets.json"),
    "dior": ("dior", "sets.json"),
    "dota": ("dota", "sets.json"),
    "yolo": ("yolo", "sets.json"),
}
LIMIT = 0.25


def nearest(boxes, wanted):
    """The threshold, by its index, at which the number of boxes is closest to the wanted one on a logarithmic scale."""
    log = lambda x: np.log(np.maximum(x, 1e-9))
    return np.argmin(np.abs(log(boxes) - log(wanted)), -1)


def mean_score_above(boxes, grid, least=0.75):
    """The lowest threshold whose boxes score at least `least` on average, from the numbers of boxes between thresholds."""
    middle = np.append((grid[:-1] + grid[1:]) / 2, 0.975)
    inside = -np.diff(boxes, axis=-1, append=0.0)
    mean = np.cumsum((inside * middle)[..., ::-1], -1)[..., ::-1] / np.maximum(boxes, 1e-9)
    enough = mean >= least
    return np.where(enough.any(-1), enough.argmax(-1), len(grid) - 1)


def thresholds(z, old, k):
    """What every rule chooses in split k for all detectors that may replace the old one: indices of thresholds."""
    grid, now, then = z["thresholds"], z["boxes_per_image"][:, k], z["old_threshold"][old, k]
    number, same = now[old, then], np.ones(len(now), int)
    out = {"old threshold": then * same, "threshold 0.5": int(np.argmin(np.abs(grid - 0.5))) * same}
    out["mean score 0.75"] = mean_score_above(now, grid)
    out["same number"] = nearest(now, number)
    # The certificate recorded these on its own images. Two of all 2,600 certificates have a share just above the limit.
    wrong, missed, boxes, objects = z["certificate"][old, k]
    middle = middle_of_window(min(wrong, LIMIT), min(missed, LIMIT), boxes, objects)
    out["middle of the window"] = nearest(now, number * middle / boxes)
    out["own threshold"] = z["old_threshold"][:, k]
    for i, m in enumerate(z["unlabelled"]):
        seen = z["boxes_on_unlabelled"][:, i, k]
        out[f"same number, {m} images"] = nearest(seen, seen[old, then])
        if m in (50, 100):
            per_object = number / z["objects_per_image"][k]
            out[f"objects counted on {m}"] = nearest(seen, per_object * z["objects_on_unlabelled"][i, k])
    for i, m in enumerate(z["labelled"]):
        out[f"{m} labelled"] = z["threshold_on_labelled"][i, old, :, k]
    return out


def kept(z):
    """For every pair of detectors the share of splits in which each rule keeps the guarantee."""
    # The shares are stored in thousandths; detector, split, threshold, tolerance.
    holds = (z["wrong"] <= 1000 * LIMIT) & (z["missed"] <= 1000 * LIMIT)
    names, out = z["detectors"], {}
    every = np.arange(len(names))
    for a in range(len(names)):
        splits = np.flatnonzero(
            z["old_tolerance"][a] >= 0
        )  # those in which the old detector got a certificate
        count = {}
        for k in splits:
            ok = holds[:, k, :, z["old_tolerance"][a, k]]
            for rule, t in thresholds(z, a, k).items():
                count[rule] = count.get(rule, 0) + ok[every, t]
            count["any threshold"] = count.get("any threshold", 0) + ok.any(1)
        for b in every[every != a] if splits.size else ():
            out[str(names[a]), str(names[b])] = {r: float(n[b] / splits.size) for r, n in count.items()}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("source_data"))
    p.add_argument("--out", type=Path, help="folder for one CSV file per set with every pair and rule")
    a = p.parse_args()
    tables = {
        f: kept(dict(np.load(a.data / "shares" / f"{f}.npz")))
        for f in dict.fromkeys(f for f, _ in SETS.values())
    }
    means, off = {}, 0.0
    for s, (file, stored) in SETS.items():
        table = tables[file]
        pairs = list(csv.DictReader((a.data / f"pairs_{s}.csv").open()))
        for r in pairs:
            for rule in table[r["old"], r["new"]]:
                if f"kept {rule}" in r:
                    off = max(off, abs(float(r[f"kept {rule}"]) - table[r["old"], r["new"]][rule]))
        up = [table[r["old"], r["new"]] for r in pairs if float(r["gain"]) > 0]
        means[s] = {rule: 100 * np.mean([u[rule] for u in up]) for rule in up[0]}
        stored = json.loads((a.data / stored).read_text())[s]["groups"]["higher AP50"]["kept"]
        off_mean = max(abs(means[s][rule] - stored[rule][0]) for rule in means[s])
        print(f"{s}: {len(up)} upgrades, largest difference to the stored means {off_mean:.3f} points")
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            with (a.out / f"kept_{s}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["old", "new", *up[0]])
                w.writerows(
                    [r["old"], r["new"], *(round(v, 4) for v in table[r["old"], r["new"]].values())]
                    for r in pairs
                )
    print(f"largest difference to the stored values of single pairs {off:.4f} (they are rounded to 0.001)\n")
    rules = list(dict.fromkeys(r for s in SETS for r in means[s]))
    print(f"{'Guarantee kept (%)':28s}" + "".join(f"{s:>12s}" for s in SETS))
    for r in rules:
        print(f"{r:28s}" + "".join(f"{means[s][r]:12.1f}" if r in means[s] else f"{'-':>12s}" for s in SETS))


if __name__ == "__main__":
    main()
