"""From boxes and annotations to the two shares of errors of an image. Boxes are given as x, y, width, height."""

import json
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

NOTHING = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))  # boxes, scores and classes of an empty image


def overlap(a, b):
    """Intersection over union of every box in a with every box in b."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    both = np.prod(np.clip(high - low, 0, None), 2)
    area_a, area_b = np.prod(a[:, 2:], 1), np.prod(b[:, 2:], 1)
    return both / np.maximum(area_a[:, None] + area_b[None] - both, 1e-12)


def errors_of_image(boxes, scores, classes, true_boxes, true_classes, thresholds, least_overlap=0.5):
    """Shares of wrong boxes and of missed objects at every threshold: an array of thresholds x 2.

    Boxes and objects of one class are matched one to one, with as many pairs as possible among those that
    overlap by at least `least_overlap`. The share of wrong boxes of an image without boxes is zero, and so is
    the share of missed objects of an image without objects.
    """
    scores, objects = np.asarray(scores, float), len(true_classes)
    if scores.size and objects:
        same_class = np.asarray(classes).reshape(-1, 1) == np.asarray(true_classes).reshape(1, -1)
        allowed = (overlap(boxes, true_boxes) >= least_overlap) & same_class
    out = np.zeros((len(thresholds), 2))
    for i, t in enumerate(thresholds):
        keep = scores >= t
        n = int(keep.sum())
        correct = 0
        if n and objects:
            pairs = maximum_bipartite_matching(csr_matrix(allowed[keep]), perm_type="column")
            correct = int((pairs >= 0).sum())
        out[i] = (n - correct) / n if n else 0.0, (objects - correct) / objects if objects else 0.0
    return out


def read_results(path, most=100):
    """The boxes of a detector from a file in the result format of COCO.

    The file is a list of {"image_id", "category_id", "bbox", "score"}. Returns {image: (boxes, scores, classes)}
    with the `most` boxes of the highest scores per image.
    """
    by_image = defaultdict(list)
    with open(path) as f:
        for r in json.load(f):
            by_image[r["image_id"]].append(r)
    out = {}
    for image, rows in by_image.items():
        rows = sorted(rows, key=lambda r: -r["score"])[:most]
        boxes, scores = (
            np.array([r["bbox"] for r in rows], float),
            np.array([r["score"] for r in rows], float),
        )
        out[image] = boxes, scores, np.array([r["category_id"] for r in rows])
    return out


def read_truth(path):
    """The objects from a file in the annotation format of COCO: {image: (boxes, classes)}, in its order of images.

    Regions that are marked as crowds are left out.
    """
    with open(path) as f:
        d = json.load(f)
    by_image = {image["id"]: [] for image in d["images"]}
    for a in d["annotations"]:
        if not a.get("iscrowd"):
            by_image[a["image_id"]].append(a)
    return {
        image: (
            np.array([a["bbox"] for a in rows], float).reshape(-1, 4),
            np.array([a["category_id"] for a in rows]),
        )
        for image, rows in by_image.items()
    }
