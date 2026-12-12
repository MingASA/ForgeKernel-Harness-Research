"""Bound a G5 instruction to its trial. The recipe remains available as reference."""

from __future__ import annotations


def guidance(original: str, readings: list[tuple[int, float]], *, timing_only: bool) -> str:
    """Render for the current segment only. A trial needs an independent reading."""
    if not readings:
        if timing_only:
            return original.partition("Acceptance = NCU")[0].rstrip() + (
                " NCU is unavailable. Verify the emitted schedule first. "
                "Only measured device time can establish a speedup.\n"
            )
        return original
    compact = ", ".join(f"i{i} {value:.6g}" for i, value in readings[-3:])
    return (
        "- The G5 direction below has already been tried. Its recipe is evidence "
        "of feasibility, not an instruction to repeat it. Recent independent "
        f"readings (ms): {compact}.\n"
        f"- Prior hypothesis: {original.split('direction: ', 1)[-1].split('.. **Do not')[0].strip()}\n"
        "- Keep M0 and the milestone fixed. Within this segment, change a different "
        "dependency or issue position. Make one falsifiable prediction about the "
        "emitted instructions. Avoid restoring an already measured schedule as a "
        "new optimization. Preserve correctness, resource limits and wait safety. "
        "If no distinct trial is justified, report EXHAUSTED with the evidence. "
        + (
            "NCU is unavailable. Only measured device time establishes a gain.\n"
            if timing_only
            else "Check the segment's stall share and NCU time.\n"
        )
    )
