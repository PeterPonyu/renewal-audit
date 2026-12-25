import numpy as np
import pytest

from renewal_audit import Audit, audit


def losses(rng, images, wrong, missed, thresholds=3):
    """Shares of errors of made-up images: averages over a few boxes and objects."""
    n = rng.integers(1, 9, (images, 1, 1))
    p = np.broadcast_to(np.array([wrong, missed]), (images, thresholds, 2))
    return rng.binomial(n, p) / n


def test_a_detector_with_small_errors_is_renewed_soon():
    x = audit(losses(np.random.default_rng(0), 1600, 0.12, 0.12))
    assert x.decision == "renewed" and x.threshold in (0, 1, 2) and x.labels < 200


def test_a_detector_with_large_errors_is_refused_soon():
    x = audit(losses(np.random.default_rng(1), 1600, 0.4, 0.1))
    assert x.decision == "refused" and x.labels < 200 and set(x.why) == {"a limit is probably broken"}


def test_a_broken_guarantee_is_rarely_renewed():
    """One share lies at its limit, the other below: the allowed probability of a renewal is 5%."""
    renewed = 0
    for seed in range(200):
        x = audit(losses(np.random.default_rng(seed), 400, 0.25, 0.15), budget=400, give_up=False)
        renewed += x.decision == "renewed"
    assert renewed <= 14


def test_a_hopeless_threshold_is_given_up():
    y = losses(np.random.default_rng(3), 1600, 0.24, 0.24)
    early, late = audit(y, budget=300), audit(y, budget=300, give_up=False)
    assert early.decision == "refused" and early.labels < late.labels == 300
    assert "the budget is unlikely to suffice" in early.why


def test_one_image_at_a_time_gives_the_same_result():
    y = losses(np.random.default_rng(4), 1600, 0.15, 0.18)
    whole, step = audit(y), Audit()
    for image in y:
        if step.add(image):
            break
    assert (whole.decision, whole.threshold, whole.labels) == (step.decision, step.threshold, step.labels)
    assert len(step.history) == step.labels
    with pytest.raises(RuntimeError):
        step.add(y[0])


def test_one_error_and_one_threshold():
    x = audit(np.zeros((100, 1, 1)), limits=(0.1,), parts=(1.0,))
    assert x.decision == "renewed" and x.threshold == 0


def test_wrong_input():
    with pytest.raises(ValueError):
        Audit(limits=(0.0, 0.2))
    with pytest.raises(ValueError):
        Audit(parts=(0.5, 0.6))
    with pytest.raises(ValueError):
        Audit().add(np.full((3, 2), 1.2))
    with pytest.raises(ValueError):
        Audit().add(np.full((3, 2), np.nan))
