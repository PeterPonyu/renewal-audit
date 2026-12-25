"""Repeats 1,560 audits of four real upgrades with the audit of this package and compares them with the results of the study.

    python -m reproduce.audits [--data source_data] [--processes 8]

The study used a fast program in C. For each of the four upgrades, audits_repeated.npz holds for every split and first threshold the
shares of errors on the images of the place (losses: threshold x error x image), the order in which images were drawn in four audits
(order: audit x label), and the results (result: audit x form x [renewed, labels]). The four forms of the audit are: one threshold,
one threshold that never gives up, three thresholds, three thresholds that never give up."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from renewal_audit import audit

FORMS = (
    "one threshold",
    "one threshold, never gives up",
    "three thresholds",
    "three thresholds, never gives up",
)


def repeat(setting):
    """All audits of one upgrade, split and first threshold: rows of form, renewed and labels here, renewed and labels in the study."""
    losses, order, result = setting
    rows = []
    for run, images in enumerate(order):
        drawn = losses[:, :, images].transpose(2, 0, 1).astype(float)  # label x threshold x error
        for form in range(4):
            if run and form in (1, 3):  # the forms that never give up were run once
                continue
            one = form < 2
            a = audit(
                drawn[:, 1:2] if one else drawn,
                parts=(1.0,) if one else (0.25, 0.5, 0.25),
                give_up=form in (0, 2),
            )
            rows.append((form, a.decision == "renewed", a.labels, *result[run, form]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("source_data"))
    p.add_argument("--processes", type=int, default=8)
    a = p.parse_args()
    z = np.load(a.data / "audits_repeated.npz")
    settings = sorted({k.rsplit(" | ", 1)[0] for k in z.files})
    work = [[z[f"{s} | {x}"] for x in ("losses", "order", "result")] for s in settings]
    with ProcessPoolExecutor(a.processes) as pool:
        rows = np.array([r for part in pool.map(repeat, work) for r in part], int)
    for f, name in enumerate(FORMS):
        r = rows[rows[:, 0] == f]
        same, labels = (r[:, 1] == r[:, 3]).sum(), (r[:, 2] == r[:, 4]).sum()
        print(
            f"{name:32s} {len(r):4d} audits, {same} with the same decision, {labels} with the same number of labels"
        )
    renewed = rows[(rows[:, 0] == 2)]
    print(
        f"{len(rows)} audits in {len(settings)} settings; with three thresholds {100 * renewed[:, 1].mean():.1f}% end in a renewal"
    )


if __name__ == "__main__":
    main()
