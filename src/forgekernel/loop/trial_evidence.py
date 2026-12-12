"""Optional symmetric use of paired confirmations at patch judgment time."""

import math
from statistics import median


def _pair(event, cluster, window, target, max_spread):
    if (
        event.get("verdict") not in ("target", "unconfirmed")
        or event.get("cluster") != cluster
        or event.get("window") != window
        or event.get("equivalence_ratio") != target
    ):
        return None
    samples = event.get("samples") or []
    if len(samples) != 2 or len({s.get("job") for s in samples if s.get("job")}) != 2:
        return None
    conditions = {
        (s.get("node"), tuple(w.get("name") for w in s.get("workloads", []))) for s in samples
    }
    if len(conditions) != 1:
        return None
    node, names = conditions.pop()
    if not node or not names or not all(names):
        return None
    ratios = [s.get("ratio") for s in samples]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in ratios):
        return None
    value = median(ratios)
    if max(ratios) / min(ratios) - 1 > max_spread or event.get("median_ratio") != value:
        return None
    return (node, names), value


def confirmed_patch_ratios(before, after, events, *, cluster, window, target, max_spread):
    """Input segments are (iter, sha, raw ratio) for valid KEEPs in this cluster.

    Require evidence for both original winners. A lower single draw may still
    win on confirmation. Never substitute a median on one side only.
    """

    def side(rows):
        if not rows:
            return None
        best = max(raw for _, _, raw in rows)
        winners = {sha for _, sha, raw in rows if raw == best}
        if len(winners) != 1:
            return None
        winner = next(iter(winners))
        measured = {}
        for i, sha, raw in rows:
            event = events.get(sha)
            if (
                not event
                or event.get("sha") != sha
                or event.get("iter") != i
                or event.get("ratio") != round(raw, 4)
            ):
                continue
            pair = _pair(event, cluster, window, target, max_spread)
            if pair:
                measured[sha] = pair
        if winner not in measured:
            return None
        key = measured[winner][0]
        value, sha = max((v, s) for s, (k, v) in measured.items() if k == key)
        return key, value, sha

    a, b = side(before), side(after)
    if not a or not b or a[0] != b[0] or a[2] == b[2]:
        return None
    return a[1], b[1], a[2], b[2]
