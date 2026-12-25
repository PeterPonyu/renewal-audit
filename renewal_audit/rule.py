"""The threshold of a new detector, chosen without labels: the one at which the number of boxes stays the same."""

import numpy as np


def number_of_boxes(scores, images, threshold):
    """Mean number of boxes per image that score at least `threshold`.

    scores   the scores of all boxes on `images` images
    """
    return float((np.asarray(scores, float) >= threshold).sum()) / images


def same_number(scores, images, number, grid=None):
    """The threshold at which a detector returns `number` boxes per image.

    scores   the scores of all boxes of the new detector on the images of the place, low ones included
    images   how many images these are, those without any box included
    number   boxes per image: what the old detector returns on the same images, or what its certificate recorded
    grid     thresholds to choose from; without a grid, the threshold is placed between two scores
    """
    s = np.sort(np.asarray(scores, float))[::-1]
    if not s.size or number <= 0 or images <= 0:
        raise ValueError("needs at least one box, a positive number and at least one image")
    if grid is not None:
        g = np.sort(np.asarray(grid, float))
        have = np.array([(s >= t).sum() / images for t in g])
        return float(g[np.argmin(np.abs(np.log(np.maximum(have, 1e-9)) - np.log(number)))])
    k = int(round(number * images))
    if k > s.size:
        raise ValueError(
            f"the detector has only {s.size / images:.2f} boxes per image and {number:.2f} are wanted: "
            "keep its boxes with lower scores"
        )
    k = max(k, 1)
    return float(s[k - 1] if k == s.size else (s[k - 1] + s[k]) / 2)


def safe_window(wrong, missed, boxes, objects, limits=(0.25, 0.25)):
    """How far the number of boxes may move: the lowest and the highest safe number per image.

    Take a new detector that finds at least as many objects as the old one when both return the old number of
    boxes. With a number inside the window it keeps both limits, whatever its other boxes are; with a number
    outside, some such detector breaks one. This holds exactly for shares of all boxes and of all objects.

    wrong, missed    shares of wrong boxes and of missed objects of the old detector
    boxes, objects   boxes that it returns and objects that there are, per image
    """
    most_wrong, most_missed = limits
    if wrong > most_wrong or missed > most_missed:
        raise ValueError("the old detector does not keep the limits itself")
    low = max(wrong / most_wrong, 1 - objects / boxes * (most_missed - missed), 0.0)
    high = (1 - wrong) / (1 - most_wrong)
    return low * boxes, high * boxes


def middle_of_window(wrong, missed, boxes, objects, limits=(0.25, 0.25)):
    """The geometric middle of the safe window, for certificates that left much room in one limit only."""
    low, high = safe_window(wrong, missed, boxes, objects, limits)
    return float(np.sqrt(max(low, 1e-9) * high))


def corrected_number(boxes, objects_then, objects_now):
    """The certified number of boxes for scenes that became busier or quieter: in proportion to the objects."""
    return boxes / objects_then * objects_now
