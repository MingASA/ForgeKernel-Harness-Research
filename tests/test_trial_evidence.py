"""Research switches never relax correctness or consume future readings."""

from copy import deepcopy

import pytest

from forgekernel.inner.trajectory import IterationRecord, append_record
from forgekernel.loop.driver import _PendingPatch, _judge_patch, _student_prompt
from forgekernel.loop.trial_evidence import confirmed_patch_ratios
from test_loop_driver import FakeBackend, _ctx, _ratio_rows


def test_trial_needs_an_independent_green_row_in_this_segment(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, FakeBackend([], []))
    ctx.g5_note = "- G5, locus = `D0.9`, direction: issue earlier.. **Do not change M0. Acceptance = NCU time.\n"
    ctx.fresh_recipe = "recipe"
    ctx.g5_start = 1
    monkeypatch.setenv("EXPERIMENT_NCU_DISABLED", "1")
    _ratio_rows(ctx, [(1.1, 1.12)])
    for i, kwargs in enumerate([dict(reading_of=0), dict(cluster="elsewhere"), dict()], 1):
        append_record(
            ctx.status_path,
            IterationRecord(
                iter=i,
                decision_id="D0.9",
                change="test",
                verdict="KEEP",
                correctness=True,
                device_median_ms=1.2,
                **kwargs,
            ),
        )
    original = _student_prompt(ctx, 4)
    assert ctx.g5_note in original and "Read and apply it first" in original
    ctx.g5_trial = True
    first = _student_prompt(ctx, 3)
    assert "Read and apply it first" in first and "Acceptance = NCU" not in first
    after = _student_prompt(ctx, 4)
    assert "i3 1.2" in after and "Read and apply it first" not in after
    assert "Binding scope from the original diagnosis: `D0.9`" in after
    assert "NCU is unavailable" in after
    ctx.g5_start = 4
    assert "Read and apply it first" in _student_prompt(ctx, 5)


def event(i, ratio, values):
    return dict(
        iter=i,
        sha=f"s{i}",
        ratio=ratio,
        cluster="",
        window="device",
        equivalence_ratio=1.45,
        verdict="target" if i == 2 else "unconfirmed",
        median_ratio=sum(values) / 2,
        samples=[
            dict(node="local", job=f"j{i}-{j}", ratio=v, workloads=[dict(name="m8")])
            for j, v in enumerate(values)
        ],
    )


OLD = event(0, 1.4554, [1.431, 1.4313])
RUNNER = event(1, 1.4551, [1.446, 1.448])
NEW = event(2, 1.455, [1.4603, 1.4556])


@pytest.mark.parametrize("use_pairs,expected", [(False, "REVERT_PATCH"), (True, "KEEP_PATCH")])
def test_stop_and_patch_use_the_same_available_evidence(tmp_path, use_pairs, expected):
    ctx = _ctx(tmp_path, FakeBackend([], []))
    ctx.meta_status_path = None
    ctx.ref_in_job, ctx.equivalence_ratio = True, 1.45
    ctx.confirmed_patch = use_pairs
    ctx.paired_memo = {"s0": OLD, "s1": RUNNER}
    ctx.paired_stop = NEW
    _ratio_rows(ctx, [(0.0583, 1.4554), (0.0574, 1.4551), (0.0569, 1.455)])
    patch = _PendingPatch(
        best_before=0.0583, milestone_before="snap", good_ref="s0", records_before=1
    )
    assert _judge_patch(ctx, patch) == expected


@pytest.mark.parametrize(
    "mismatch",
    [
        "sha",
        "iter",
        "cluster",
        "window",
        "equivalence_ratio",
        "ratio",
        "verdict",
        "median_ratio",
        "node",
        "job",
        "workloads",
    ],
)
def test_fall_back_if_a_winner_is_unconfirmed_or_noncomparable(mismatch):
    bad = deepcopy(RUNNER)
    if mismatch in ("node", "workloads"):
        bad["samples"][0][mismatch] = [] if mismatch == "workloads" else ""
    elif mismatch == "job":
        bad["samples"][0]["job"] = bad["samples"][1]["job"]
    else:
        bad[mismatch] = None
    assert (
        confirmed_patch_ratios(
            [(0, "s0", 1.4554)],
            [(1, "s1", 1.4551), (2, "s2", 1.455)],
            {"s0": OLD, "s1": bad, "s2": NEW},
            cluster="",
            window="device",
            target=1.45,
            max_spread=0.05,
        )
        is None
    )
