"""Small standalone acquisition rule. Dependencies limited to the standard library."""

from dataclasses import dataclass
from math import dist, prod


@dataclass(frozen=True)
class Observation:
    changes: tuple[int, int]
    # Only accepted measurements. One ratio per shape, >1 is better.
    gain: tuple[float, float, float]


def acquire(changes, observed, *, warmup=1, cover=False, per_entry=False):
    if not observed or len(observed) < warmup:
        return True, "warmup"
    if cover and any(
        v < min(col) or v > max(col)
        for v, col in zip(changes, zip(*(x.changes for x in observed)))
    ):
        return True, "outside"
    nearest = min(observed, key=lambda o: dist(changes, o.changes))
    a, b, c = nearest.gain
    decision = (a * b > 1 or c > 1) if per_entry else prod(nearest.gain) > 1
    return decision, "neighbor"
