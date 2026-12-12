"""Replayable sequential arms. Observations are random-1 measurements only."""

from statistics import geometric_mean as gm


def choose(arms, observe, strategy, margin=0.015):
    """Read one arm at a time. The provider never needs to expose the suffix."""
    if strategy not in {
        "base",
        "all",
        "shape",
        "first",
        "stop",
        "stop_shape",
        "threshold",
    }:
        raise ValueError(strategy)
    scores = {"base": observe("base")}
    for a in arms:
        if strategy == "base":
            break
        scores[a] = observe(a)
        if strategy == "first":
            break
        if (
            strategy in ("stop", "stop_shape")
            and gm(scores[a].values()) >= 1 + margin
            and min(scores[a].values()) >= 1 - margin
        ):
            break
    if strategy in ("shape", "stop_shape"):
        picks = {m: max(scores, key=lambda arm: scores[arm][m]) for m in scores["base"]}
    else:
        best = max(scores, key=lambda arm: gm(scores[arm].values()))
        if strategy == "threshold" and gm(scores[best].values()) < 1 + margin:
            best = "base"
        picks = {m: best for m in scores["base"]}
    return picks, list(scores)[1:]
