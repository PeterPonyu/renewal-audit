"""Three commands for the update of an object detector. Files are in the formats of COCO."""

import argparse
import math

import numpy as np

from . import (
    Audit,
    corrected_number,
    errors_of_image,
    number_of_boxes,
    read_results,
    read_truth,
    safe_window,
    same_number,
)
from .boxes import NOTHING


def scores_of(results):
    return np.concatenate([scores for _, scores, _ in results.values()]) if results else np.zeros(0)


def threshold(a):
    old = read_results(a.old, a.most) if a.old else {}
    new = read_results(a.new, a.most)
    images = a.images or len(set(old) | set(new))
    number = a.number or number_of_boxes(scores_of(old), images, a.old_threshold)
    if a.objects_then and a.objects_now:
        number = corrected_number(number, a.objects_then, a.objects_now)
    found = same_number(scores_of(new), images, number)
    print(f"wanted         {number:.2f} boxes per image")
    if a.old_threshold is not None:
        there = number_of_boxes(scores_of(new), images, a.old_threshold)
        print(f"old threshold  {a.old_threshold:.3f}: the new detector returns {there:.2f} boxes per image")
    print(f"new threshold  {found:.3f}: it returns {number_of_boxes(scores_of(new), images, found):.2f}")


def window(a):
    low, high = safe_window(a.wrong, a.missed, a.boxes, a.objects, a.limits)
    print(
        f"safe numbers  {low:.2f} to {high:.2f} boxes per image, middle {math.sqrt(max(low, 1e-9) * high):.2f}"
    )


def audit(a):
    truth, new = read_truth(a.truth), read_results(a.new, a.most)
    order = list(truth)
    if a.shuffle is not None:
        np.random.default_rng(a.shuffle).shuffle(order)
    tried = [round(a.threshold + d, 6) for d in (-a.step, 0, a.step)]
    x = Audit(limits=tuple(a.limits), delta=a.delta, budget=a.budget)
    for image in order:
        if x.add(errors_of_image(*new.get(image, NOTHING), *truth[image], tried, a.overlap)):
            break
    if x.decision == "renewed":
        print(f"renewed at threshold {tried[x.threshold]:g} after {x.labels} labelled images")
    elif x.decision == "refused":
        print(f"refused after {x.labels} labelled images")
        for t, why in zip(tried, x.why):
            print(f"  {t:g}: {why or 'the budget is used up'}")
    else:
        print(f"no decision after all {x.labels} labelled images")
        print("draw more images at random, append them to the file and run the command again")


def main(argv=None):
    p = argparse.ArgumentParser(prog="renewal_audit", description=__doc__)
    commands = p.add_subparsers(required=True, metavar="COMMAND")

    q = commands.add_parser(
        "threshold", help="where the new detector returns as many boxes as the old one, without labels"
    )
    q.set_defaults(run=threshold)
    q.add_argument("--new", required=True, help="boxes of the new detector, low scores included")
    q.add_argument("--old", help="boxes of the old detector on the same images")
    q.add_argument("--old-threshold", type=float, help="the threshold of the old detector")
    q.add_argument("--number", type=float, help="boxes per image from the old certificate, instead of --old")
    q.add_argument("--images", type=int, help="number of images, if some have no box in either file")
    q.add_argument("--objects-then", type=float, help="objects per image when the old detector was certified")
    q.add_argument("--objects-now", type=float, help="objects per image now, counted on some images")
    q.add_argument("--most", type=int, default=100, help="boxes that are kept per image (100)")

    q = commands.add_parser("window", help="how far the number of boxes may move")
    q.set_defaults(run=window)
    q.add_argument("--wrong", type=float, required=True, help="share of wrong boxes of the old detector")
    q.add_argument("--missed", type=float, required=True, help="share of missed objects of the old detector")
    q.add_argument("--boxes", type=float, required=True, help="its boxes per image")
    q.add_argument("--objects", type=float, required=True, help="objects per image")
    q.add_argument("--limits", type=float, nargs=2, default=(0.25, 0.25), metavar=("WRONG", "MISSED"))

    q = commands.add_parser(
        "audit", help="proves with labelled images that the new detector keeps the limits"
    )
    q.set_defaults(run=audit)
    q.add_argument(
        "--truth", required=True, help="labelled images, in the random order in which they were drawn"
    )
    q.add_argument("--new", required=True, help="boxes of the new detector")
    q.add_argument(
        "--threshold", type=float, required=True, help="tried first; its two neighbours are tried as well"
    )
    q.add_argument("--step", type=float, default=0.025, help="distance of the neighbours (0.025)")
    q.add_argument("--limits", type=float, nargs=2, default=(0.25, 0.25), metavar=("WRONG", "MISSED"))
    q.add_argument(
        "--overlap", type=float, default=0.5, help="overlap from which a box matches an object (0.5)"
    )
    q.add_argument(
        "--delta", type=float, default=0.05, help="allowed probability to renew a broken guarantee (0.05)"
    )
    q.add_argument("--budget", type=int, default=1600, help="largest number of labelled images (1600)")
    q.add_argument(
        "--shuffle",
        type=int,
        metavar="SEED",
        help="read the images in a random order, if all were labelled at once",
    )
    q.add_argument("--most", type=int, default=100, help="boxes that are kept per image (100)")

    a = p.parse_args(argv)
    if a.run is threshold and not a.number and (a.old is None or a.old_threshold is None):
        p.error("threshold needs --old with --old-threshold, or --number")
    a.run(a)


if __name__ == "__main__":
    main()
