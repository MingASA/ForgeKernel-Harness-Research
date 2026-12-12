"""Replay equal-size first measurements from archived native H200 evaluations.

Never reads holdouts or imports archived code. Run from the research checkout:
    python3 research/literature/shadow.py
See SHADOW.md for the selected cohort, resource metric, and causal limitations.
"""

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import geometric_mean as geo

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from common import TASKS, read_csv, source, write_csv

M = (8, 128, 1024)
G = (0, 1, 2)
FULL = tuple((m, g) for m in M for g in G)
MASKS = {f"m{m}": tuple((m, g) for g in G) for m in M}
MASKS.update({f"group{g + 1}": tuple((m, g) for m in M) for g in G})
MASKS["full"] = FULL
NAMES = {mask: name for name, mask in MASKS.items()}
for subset in combinations(FULL, 3):
    if subset not in NAMES:
        MASKS["+".join(f"{m}.{g + 1}" for m, g in subset)] = subset


@dataclass(frozen=True)
class Point:
    job: int
    rd: int
    archive: int
    fail_at: int | None
    ms: dict
    per_m: dict

    def cost(self, mask):
        # Native per-shape readings have already been rounded once.
        if mask == FULL:
            return geo(self.per_m.values())
        return geo(self.ms[i] for i in mask)


def gather(root):
    jobs = defaultdict(list)
    for r in read_csv(root / "results/candidate_shapes.csv"):
        if r["job"] and r["measurement_id"] == r["job"]:
            jobs[int(r["job"])].append(r)
    for job, rows in sorted(jobs.items()):
        # Timing-only comparison conditional on the original job's 9/9 pass.
        if not all(
            r["us"]
            and r["status"] == "PASSED"
            and r["finite_and_correct"] == "True"
            and not r["timing_exclusion"]
            and not r["original_timing_exclusion"]
            for r in rows
        ):
            continue
        assert tuple(int(r["m"]) for r in rows) == M
        assert all(int(r["correctness_input_groups"]) == 3 for r in rows)
        r = rows[0]
        log = source(root, r["evaluation_archive_round"]).parent / "gpu.log"
        obj = json.JSONDecoder().raw_decode(
            log.read_text().rsplit("=== JSON ===", 1)[1].strip()
        )[0]
        ms, per_m = {}, {}
        for rr, block in zip(
            rows, obj["experiment_per_shape"]["performance"], strict=True
        ):
            m = int(rr["m"])
            assert block["name"] == f"m{m}"
            per_m[m] = block["device_median_ms"]
            assert abs(1000 * per_m[m] - float(rr["us"])) < 1e-6
            for g, w in zip(G, block["workloads"], strict=True):
                assert (
                    len(w["device_readings_ms"])
                    == len(w["ref_device_readings_ms"])
                    == 2
                )
                ms[m, g] = w["device_median_ms"]
        failures = [int(j) for rr in rows for j in rr["failed_recheck_jobs"].split()]
        fail_at = min(failures, default=None)
        assert fail_at is None or fail_at > job
        yield Point(job, int(r["round"]), int(r["archive_round"]), fail_at, ms, per_m)


def route(mask, partial, previous_slice, slack):
    # No candidate values outside the three visible cells reach this function.
    assert set(partial) == set(mask)
    if previous_slice is None or mask == FULL:
        return True, None
    ratio = geo(partial.values()) / previous_slice
    return ratio <= 1 + slack, ratio


def frontier(points):
    return geo(min(x.per_m[m] for x in points) for m in M)


def replay(points, task, limit, policy, slack):
    mask = MASKS[policy]
    rest = tuple(k for k in FULL if k not in mask)
    all_read, promoted, trace = [], [], []
    for x in points:
        if x.rd > limit:
            continue
        # Recheck failures become known only at the later job. Identical external
        # audit timestamps are assumed across arms to isolate screening.
        all_read = [p for p in all_read if p.fail_at is None or p.fail_at > x.job]
        promoted = [p for p in promoted if p.fail_at is None or p.fail_at > x.job]
        best = min(promoted, key=lambda p: p.cost(FULL), default=None)
        parent = best.rd if best else None
        take, ratio = route(
            mask, {i: x.ms[i] for i in mask}, best.cost(mask) if best else None, slack
        )
        # Evaluation only: reference events come from the unfiltered stream.
        full_best = min(all_read, key=lambda p: p.cost(FULL), default=None)
        gain = (1 - x.cost(FULL) / full_best.cost(FULL)) if full_best else 0
        independent = (
            (1 - x.cost(rest) / full_best.cost(rest)) if rest and full_best else 0
        )
        if take:
            promoted.append(x)
        all_read.append(x)
        trace.append(
            {
                "task": task,
                "limit": limit,
                "policy": policy,
                "slack": slack,
                "job": x.job,
                "rd": x.rd,
                "archive": x.archive,
                "parent": parent,
                "relative_ms": ratio,
                "promote": int(take),
                "unfiltered_gain": gain,
                "nonoverlap_gain": independent if rest else None,
                "is_record": int(gain > 0.015),
                "recheck_at": x.fail_at,
                "frontier_loss": 1 - frontier(all_read) / frontier(promoted),
            }
        )

    # Endpoint auditing can exclude a later failure, never the earlier routing.
    def final(pool):
        return [p for p in pool if p.fail_at is None]

    def single(pool):
        return min(x.cost(FULL) for x in final(pool))

    count = len(trace)
    skipped = sum(1 - r["promote"] for r in trace)
    total = {
        "task": task,
        "limit": limit,
        "policy": policy,
        "slack": slack,
        "n": count,
        "skip": skipped,
        "readings_avoided": skipped * 4 * (9 - len(mask)),
        "readings_total": count * 36,
        "shape_count": len({m for m, g in mask}),
        "provisional_records": sum(r["is_record"] for r in trace),
        "safe_records": sum(r["is_record"] and not r["recheck_at"] for r in trace),
        "missed_safe": sum(
            r["is_record"] and not r["recheck_at"] and not r["promote"] for r in trace
        ),
        "heldout_miss": (
            sum(
                r["nonoverlap_gain"] > 0.015
                and not r["promote"]
                and not r["recheck_at"]
                for r in trace
            )
            if rest
            else None
        ),
        "missed": sum(r["is_record"] and not r["promote"] for r in trace),
        "missed_rounds": " ".join(
            str(r["rd"]) for r in trace if r["is_record"] and not r["promote"]
        ),
        "single_loss_pct": round(100 * (1 - single(all_read) / single(promoted)), 4),
        "shape_loss_pct": round(
            100 * (1 - frontier(final(all_read)) / frontier(final(promoted))), 4
        ),
        "worst_prefix_loss_pct": round(100 * max(r["frontier_loss"] for r in trace), 4),
    }
    return total, trace


def main():
    summaries, traces = [], []
    for task, root in TASKS.items():
        points = list(gather(root))
        last = max(
            int(row["round"]) for row in read_csv(root / "results/candidate_shapes.csv")
        )
        for limit in sorted({100, last}):
            for policy, mask in MASKS.items():
                if limit != 100 and mask not in NAMES:
                    continue
                for slack in (
                    (0.015,)
                    if mask not in NAMES
                    else ((0,) if policy == "full" else (0, 0.015, 0.03))
                ):
                    total, rows = replay(points, task, limit, policy, slack)
                    summaries.append(total)
                    if limit == 100 and slack == 0.015 and mask in NAMES:
                        traces.extend(rows)
                    if policy == "full":
                        assert (
                            total["skip"]
                            == total["single_loss_pct"]
                            == total["shape_loss_pct"]
                            == 0
                        )
    write_csv(OUT / "shadow_summary.csv", summaries)
    write_csv(OUT / "shadow_decisions.csv", traces)
    policy_rows = []
    for policy in MASKS:
        if policy == "full":
            continue
        rows = [
            r
            for r in summaries
            if r["limit"] == 100 and r["policy"] == policy and r["slack"] == 0.015
        ]
        policy_rows.append(
            dict(
                policy=policy,
                coverage=rows[0]["shape_count"],
                **{
                    k: sum(row[k] for row in rows)
                    for k in (
                        "n",
                        "skip",
                        "readings_avoided",
                        "readings_total",
                        "provisional_records",
                        "missed",
                        "safe_records",
                        "missed_safe",
                        "heldout_miss",
                    )
                },
                worst_prefix_loss_pct=max(row["worst_prefix_loss_pct"] for row in rows),
                worst_end_loss_pct=max(row["shape_loss_pct"] for row in rows),
            )
        )
    assert len(policy_rows) == 84
    write_csv(OUT / "mask_audit.csv", policy_rows)


if __name__ == "__main__":
    main()
