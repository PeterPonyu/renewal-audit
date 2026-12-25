"""Does a new detector keep the error limits? An audit of labelled images that stops as soon as it can.

For every threshold and every kind of error the audit keeps a wealth. It starts at one, and on every labelled
image a part of it is bet on the error lying below its limit. If the limit is broken, the wealth ever reaches
1/x with probability at most x. A threshold that holds the part w of the error probability delta is renewed when
the wealths of all its errors stand at 1/(w delta) or above. A broken guarantee is therefore renewed with
probability at most delta, however often the wealth is looked at and whenever the audit stops.
"""

import math
from dataclasses import dataclass, field

import numpy as np

BROKEN = "a limit is probably broken"
BUDGET = "the budget is unlikely to suffice"


def best_bet(gains, limit, cap):
    """The bet in [0, cap] that would have made the wealth largest on the gains seen so far.

    A gain is the limit minus the loss. Two pseudo-losses keep the first bets moderate: 0 with weight
    2 - limit and 1 with weight limit.
    """
    x = np.append(np.asarray(gains, float), (limit, limit - 1.0))
    weight = np.ones(x.size)
    weight[-2:] = 2.0 - limit, limit

    def slope(bet):
        return float((weight * x / (1.0 + bet * x)).sum())

    if slope(0.0) <= 0:
        return 0.0
    if slope(cap) >= 0:
        return cap
    low, high = 0.0, cap  # the logarithm of the wealth is concave in the bet, so its slope changes sign once
    for _ in range(60):
        bet = (low + high) / 2
        low, high = (bet, high) if slope(bet) > 0 else (low, bet)
    return (low + high) / 2


@dataclass
class Audit:
    """One audit. Call add(losses) for every labelled image until it returns "renewed" or "refused".

    limits   the largest mean of every kind of error, e.g. (0.25, 0.25) for wrong boxes and missed objects
    delta    the probability with which a broken guarantee may be renewed
    parts    how delta is shared among the thresholds; the default suits three neighbours, best guess in the middle
    budget   the largest number of labelled images
    give_up  drop a threshold when the budget is unlikely to suffice, from 50 labels on
    cap      the largest part of a wealth that a single image can cost
    """

    limits: tuple = (0.25, 0.25)
    delta: float = 0.05
    parts: tuple = (0.25, 0.5, 0.25)
    budget: int = 1600
    give_up: bool = True
    cap: float = 0.65
    labels: int = field(default=0, init=False)
    decision: str = field(default=None, init=False)
    threshold: int = field(default=None, init=False)  # which of the thresholds was renewed, by its index
    why: list = field(default=None, init=False)  # for every dropped threshold the reason
    history: list = field(default_factory=list, init=False)  # after every label: log wealth, evidence against

    def __post_init__(self):
        limit, parts = np.asarray(self.limits, float), np.asarray(self.parts, float)
        if not (0 < self.delta < 1 and (limit > 0).all() and (limit < 1).all()):
            raise ValueError("limits and delta must lie between 0 and 1")
        if not ((parts > 0).all() and parts.sum() <= 1 + 1e-12):
            raise ValueError("the parts must be positive and add up to at most 1")
        shape = parts.size, limit.size  # thresholds x errors
        self._limit, self._bar = limit, np.log(1 / (parts * self.delta))
        self._open = np.ones(parts.size, bool)  # thresholds that are still in the audit
        self._gains = [[] for _ in self.parts]
        self._wealth, self._against = np.zeros(shape), np.zeros(shape)  # logarithms
        self._bet, self._bet_against = np.zeros(shape), np.zeros(shape)
        self._next_choice = 1.0
        self.why = [None] * parts.size

    def _labels_needed(self, j, gains):
        """A hopeful guess: how many more labels threshold j needs if every loss were two standard errors lower."""
        need = 0.0
        for c, limit in enumerate(self._limit):
            lack = self._bar[j] - self._wealth[j, c]
            if lack > 0:
                x = gains[:, c]
                hopeful = np.minimum(x + 2 * x.std(ddof=1) / math.sqrt(x.size), limit)
                growth = np.log1p(best_bet(hopeful, limit, self.cap / (1 - limit)) * hopeful).mean()
                need = max(need, lack / growth if growth > 0 else math.inf)
        return need

    def _choose_bets(self):
        for j in np.flatnonzero(self._open):
            gains = np.array(self._gains[j], float).reshape(self.labels, self._limit.size)
            for c, limit in enumerate(self._limit):
                self._bet[j, c] = best_bet(gains[:, c], limit, self.cap / (1 - limit))
                self._bet_against[j, c] = best_bet(-gains[:, c], 1 - limit, self.cap / limit)
            if (
                self.give_up
                and self.labels >= 50
                and self.labels + self._labels_needed(j, gains) > self.budget
            ):
                self._open[j], self.why[j] = False, BUDGET

    def add(self, losses):
        """Take the next labelled image. Returns the decision, or None as long as there is none.

        losses   thresholds x errors: the shares of errors of the new detector on this image
        """
        if self.decision:
            raise RuntimeError("the audit has already decided")
        y = np.asarray(losses, float).reshape(self._wealth.shape)
        if not ((y >= 0) & (y <= 1)).all():
            raise ValueError("losses must lie between 0 and 1")
        # Bets are chosen before the first label and again whenever the number of labels has grown by a tenth.
        if self.labels + 1 == math.ceil(self._next_choice - 1e-12):
            self._choose_bets()
            while math.ceil(self._next_choice - 1e-12) <= self.labels + 1:
                self._next_choice *= 1.1
            if not self._open.any():
                self.decision = "refused"
                return self.decision
        self.labels += 1
        gain = self._limit - y
        self._wealth += np.log(np.maximum(1 + self._bet * gain, 1e-300))
        self._against += np.log(np.maximum(1 - self._bet_against * gain, 1e-300))
        least = self._wealth.min(1)
        against = np.logaddexp.reduce(self._against, 1) - math.log(self._limit.size)
        self.history.append((least.copy(), against.copy()))
        for j in np.flatnonzero(self._open):
            self._gains[j].append(gain[j])
        done = np.flatnonzero(self._open & (least >= self._bar))
        if done.size:
            self.threshold = int(done[np.argmax(np.asarray(self.parts)[done])])
            self.decision = "renewed"
            return self.decision
        for j in np.flatnonzero(self._open & (against >= math.log(20))):
            self._open[j], self.why[j] = False, BROKEN
        if not self._open.any() or self.labels >= self.budget:
            self.decision = "refused"
        return self.decision


def audit(losses, **options):
    """Audit images that are labelled already.

    losses   images x thresholds x errors, in the random order in which the images were drawn
    options  those of Audit
    """
    a = Audit(**options)
    for y in losses:
        if a.add(y):
            break
    return a
