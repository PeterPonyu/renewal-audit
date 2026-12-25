"""Writes three small files about made-up images: truth.json, old.json and new.json.

    python examples/make_example.py [FOLDER]

The new detector finds more objects than the old one and gives higher scores, as real successors often do."""

import json
import sys
from pathlib import Path

import numpy as np

IMAGES, WIDTH, HEIGHT = 2000, 640, 480
rng = np.random.default_rng(7)


def random_box():
    w, h = rng.uniform(30, 160, 2)
    return np.array([rng.uniform(0, WIDTH - w), rng.uniform(0, HEIGHT - h), w, h])


def detect(objects, found, wrong):
    """Finds every object with some probability and adds wrong boxes, whose scores are lower on average."""
    boxes = []
    for kind, box in objects:
        if rng.random() < found:
            boxes.append((kind, box + rng.normal(0, 0.04, 4) * box[[2, 3, 2, 3]], rng.beta(5, 2)))
    for _ in range(rng.poisson(wrong)):
        boxes.append((int(rng.integers(1, 4)), random_box(), rng.beta(2, 5)))
    return boxes


def rows(image, boxes):
    """Rows of a file in the result format of COCO."""
    return [
        {
            "image_id": image,
            "category_id": kind,
            "bbox": box.round(1).tolist(),
            "score": round(float(score), 4),
        }
        for kind, box, score in boxes
    ]


truth, old, new = {"images": [], "annotations": []}, [], []
for image in range(1, IMAGES + 1):
    objects = [(int(rng.integers(1, 4)), random_box()) for _ in range(1 + rng.poisson(4))]
    truth["images"].append({"id": image})
    truth["annotations"] += [
        {"image_id": image, "category_id": k, "bbox": b.round(1).tolist()} for k, b in objects
    ]
    old += rows(image, detect(objects, 0.88, 4.2))
    new += rows(image, [(k, b, s**0.5) for k, b, s in detect(objects, 0.95, 4.2)])  # roots are higher scores

folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
folder.mkdir(parents=True, exist_ok=True)
for name, content in (("truth", truth), ("old", old), ("new", new)):
    (folder / f"{name}.json").write_text(json.dumps(content))
