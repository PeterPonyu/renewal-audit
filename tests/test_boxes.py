import json

import numpy as np
import pytest

from renewal_audit import errors_of_image, overlap, read_results, read_truth
from renewal_audit.boxes import NOTHING


def test_overlap():
    a = overlap([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]])
    assert a == pytest.approx(np.array([[1, 1 / 3, 0]]))


def test_as_many_pairs_as_possible():
    """The best box overlaps both objects. If it took the one that it overlaps most, the second box would have none."""
    truth = [[0, 0, 10, 10], [0, 4, 10, 10]]
    boxes = [[0, 1, 10, 10], [0, 0, 10, 9]]
    got = errors_of_image(boxes, [0.9, 0.8], [1, 1], truth, [1, 1], [0.5], least_overlap=0.5)
    assert got.tolist() == [[0, 0]]


def test_thresholds_classes_and_shares():
    truth = [[0, 0, 10, 10], [50, 50, 10, 10]]
    boxes = [[0, 0, 10, 10], [50, 50, 10, 10], [80, 80, 10, 10]]
    got = errors_of_image(boxes, [0.9, 0.6, 0.3], [1, 2, 1], truth, [1, 1], [0.2, 0.5, 0.7, 0.95])
    assert got == pytest.approx(np.array([[2 / 3, 1 / 2], [1 / 2, 1 / 2], [0, 1 / 2], [0, 1]]))


def test_images_without_boxes_or_objects():
    assert errors_of_image(*NOTHING, [[0, 0, 5, 5]], [1], [0.5]).tolist() == [[0, 1]]
    assert errors_of_image([[0, 0, 5, 5]], [0.9], [1], np.zeros((0, 4)), [], [0.5]).tolist() == [[1, 0]]
    assert errors_of_image(*NOTHING, np.zeros((0, 4)), [], [0.5]).tolist() == [[0, 0]]


def test_files(tmp_path):
    truth = {
        "images": [{"id": 7}, {"id": 3}],
        "annotations": [
            {"image_id": 3, "category_id": 1, "bbox": [0, 0, 5, 5]},
            {"image_id": 3, "category_id": 2, "bbox": [0, 0, 9, 9], "iscrowd": 1},
        ],
    }
    found = [{"image_id": 3, "category_id": 1, "bbox": [0, 0, 5, 5], "score": s} for s in (0.2, 0.9, 0.5)]
    (tmp_path / "truth.json").write_text(json.dumps(truth))
    (tmp_path / "found.json").write_text(json.dumps(found))
    t, r = read_truth(tmp_path / "truth.json"), read_results(tmp_path / "found.json", most=2)
    assert list(t) == [7, 3] and len(t[7][1]) == 0 and t[3][1].tolist() == [1]
    assert r[3][1].tolist() == [0.9, 0.5]
