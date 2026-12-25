import numpy as np
import pytest

from renewal_audit import corrected_number, middle_of_window, number_of_boxes, safe_window, same_number


def test_same_number_returns_the_wanted_number():
    scores = np.random.default_rng(0).beta(2, 3, 7001)
    for number in (0.5, 3.0, 9.99):
        t = same_number(scores, 500, number)
        assert abs(number_of_boxes(scores, 500, t) - number) <= 0.5 / 500 + 1e-9


def test_same_number_does_not_depend_on_the_scale_of_the_scores():
    scores = np.random.default_rng(1).random(4000)
    a, b = same_number(scores, 400, 3.2), same_number(scores**3, 400, 3.2)
    assert np.array_equal(scores >= a, scores**3 >= b)


def test_grid_takes_the_closest_number():
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    assert same_number(scores, 2, 2.0, grid=[0.05, 0.25, 0.45, 0.65]) == 0.45


def test_a_detector_with_too_few_boxes_is_refused():
    with pytest.raises(ValueError, match="lower scores"):
        same_number([0.9, 0.8], 2, 1.5)


def errors(correct, boxes, objects):
    return 1 - correct / boxes, 1 - correct / objects


def test_window_is_exact():
    """The worst new detector with as many correct boxes keeps the limits just inside the window and breaks one outside."""
    rng = np.random.default_rng(2)
    for _ in range(300):
        limits = rng.uniform(0.1, 0.4, 2)
        objects, correct = rng.uniform(3, 9), 0
        boxes = objects * rng.uniform(0.7, 1.4)
        correct = min(boxes, objects) * rng.uniform(0.6, 1.0)
        wrong, missed = errors(correct, boxes, objects)
        if wrong > limits[0] or missed > limits[1]:
            continue
        low, high = safe_window(wrong, missed, boxes, objects, limits)

        def worst(number):
            """Boxes that are left out were correct, boxes that are added are wrong."""
            return errors(correct - max(boxes - number, 0), number, objects)

        for number, inside in (
            (low * 1.0001, True),
            (high * 0.9999, True),
            (low * 0.999, False),
            (high * 1.001, False),
        ):
            w, m = worst(number)
            if number > 0 and low > 0:
                assert (w <= limits[0] and m <= limits[1]) == inside


def test_window_contains_the_old_number_and_shrinks_to_it():
    low, high = safe_window(0.20, 0.10, 5.0, 4.4)
    assert low < 5.0 < high
    assert low < middle_of_window(0.20, 0.10, 5.0, 4.4) < high
    assert safe_window(0.25, 0.10, 5.0, 4.2) == pytest.approx((5.0, 5.0))


def test_an_old_detector_that_breaks_its_limits_has_no_window():
    with pytest.raises(ValueError, match="does not keep"):
        safe_window(0.3, 0.1, 5.0, 4.0)


def test_corrected_number():
    assert corrected_number(6.0, 5.0, 10.0) == 12.0
