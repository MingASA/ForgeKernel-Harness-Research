"""Replay only the current milestone judgment as each log line arrives.

This is a local intervention with frozen inputs. Historical prefix statements
following an alternative decision are not forecasts on the alternative branch.
"""

from __future__ import annotations

import re
from math import isclose
from statistics import median

from audit import ROOT
from common import TASKS, jsonl, operator, write_csv

PAIR = re.compile(
    r"^\[loop\] iter (\d+): (?:same-job median ratio|paired parity NOT confirmed)"
)
STEP = re.compile(r"^\[loop\] meta: diagnosed -> (\S+)")
PATCH = re.compile(
    r"^\[loop\] meta: patch (KEEP_PATCH|REVERT_PATCH) \(.*?same-job ratio ([.\d]+) -> ([.\d]+)"
)
EPS = 0.015


def check(r):
    """Same two-job admissibility test as _admit_paired, plus ledger integrity."""
    if r.get("window") != "device" or r.get("verdict") not in ("target", "unconfirmed"):
        return False
    jobs = r.get("samples") or []
    ratios = [s["ratio"] for s in jobs if (s.get("ratio") or 0) > 0]
    if len(jobs) != 2 or len(ratios) != 2 or len({s.get("job") for s in jobs}) != 2:
        return False
    return max(ratios) / min(ratios) - 1 <= 0.05 and isclose(
        median(ratios), r.get("median_ratio") or 0
    )


def context(r):
    return (
        r["cluster"],
        r["window"],
        r["equivalence_ratio"],
        tuple(
            (s.get("node"), tuple(w["name"] for w in s["workloads"]))
            for s in r["samples"]
        ),
    )


def adjudicate(before, after, old, new, eps=EPS):
    """Restrict to current process, scan candidates confirmed by judgment time.

    `old` and `new` are the two native incumbent ratios known to _judge_patch.
    Both winners must have confirmation. A runner-up can overtake a winner.
    """

    def eligible(rows, winning):
        return [r for r in rows if check(r) and isclose(r["ratio"], winning)]

    a, b = eligible(before, old), eligible(after, new)
    if len(a) != 1 or len(b) != 1 or context(a[0]) != context(b[0]):
        return None
    # Inputs before contain current-process prior confirmations. In this corpus
    # exactly one prior confirmation exists at the only eligible checkpoint.
    cands = [
        r
        for r in after
        if check(r) and context(r) == context(a[0]) and r["ratio"] <= new
    ]
    if any(r["sha"] == a[0]["sha"] for r in cands):
        return None
    selected = max(cands, key=lambda r: r["median_ratio"])
    gain = selected["median_ratio"] / a[0]["median_ratio"] - 1
    return (
        a[0]["iter"],
        b[0]["iter"],
        selected["iter"],
        a[0]["median_ratio"],
        b[0]["median_ratio"],
        selected["median_ratio"],
        gain,
        gain > eps,
    )


def decisions(lines, paired, k, details=None):
    issued = {}
    split = None
    for pos, l in enumerate(lines, 1):
        if l.startswith(("[forge] the loop:", "[experiment] Native search ratio")):
            issued = {}
            split = None
        if m := PAIR.match(l):
            r = paired[int(m[1])]
            assert f"{r['median_ratio']:.4f}" in l
            issued[pos] = r
            if details is not None:
                for job in r["samples"]:
                    details.append(
                        dict(
                            task=k,
                            available_at_line=pos,
                            iter=r["iter"],
                            sha=r["sha"],
                            ratio=r["ratio"],
                            target=r["equivalence_ratio"],
                            median=r["median_ratio"],
                            verdict=r["verdict"],
                            job=job["job"],
                            confirmation=job["ratio"],
                            ms=job["ms"],
                            ref_ms=job["ref_ms"],
                            **{
                                w["name"] + "_ms": w["device_median_ms"]
                                for w in job["workloads"]
                            },
                        )
                    )
        if STEP.match(l):
            split = pos
        if not (m := PATCH.match(l)):
            continue
        name = m[1]
        old, new = float(m[2]), float(m[3])
        native = new > old * (1 + EPS)
        assert native == (name == "KEEP_PATCH")
        before = [r for i, r in issued.items() if split and i < split]
        after = [r for i, r in issued.items() if split and i > split]
        result = adjudicate(before, after, old, new)
        choice = name
        if result:
            _a, _b, c, pre, raw_post, post, _gain, keep = result
            choice = "KEEP_PATCH" if keep else "REVERT_PATCH"
        yield {
            "task": k,
            "line": pos,
            "diagnosis_line": split,
            "old": old,
            "new": new,
            "original": name,
            "known_pre": " ".join(str(r["iter"]) for r in before),
            "known_post": " ".join(str(r["iter"]) for r in after),
            "eligible": bool(result),
            "pre_median": pre if result else None,
            "post_raw_winner_median": raw_post if result else None,
            "post_max_median": post if result else None,
            "selected_iter": c if result else None,
            "decision": choice,
            "flip": (name != choice),
        }


def run():
    rows = []
    details = []
    for k, p in TASKS.items():
        op = operator(p)
        pf = op / "paired_verdict.jsonl"
        paired = {r["iter"]: r for r in jsonl(pf)} if pf.exists() else {}
        # Integrity check only. A confirmation becomes visible to the replay
        # only on the corresponding parity log line below.
        status = jsonl(op / "student/status.jsonl")
        for i, entry in paired.items():
            row = status[i]
            assert row["iter"] == i and row["correctness"] and row["verdict"] == "KEEP"
            assert row["sha"] == entry["sha"] and row["cluster"] == entry["cluster"]
            assert row["vs_ref_device"] == entry["ratio"]
        lines = (op.parents[1] / "run.log").read_text().splitlines()
        rows.extend(decisions(lines, paired, k, details))
    write_csv(ROOT / "patches.csv", rows)
    write_csv(ROOT / "confirmations.csv", details)
    return rows


if __name__ == "__main__":
    run()
