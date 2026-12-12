"""Matched constrained vs independent proposal. Only the feasible locus changes."""

import json

from common import OUT, WORK, digest
from live import run


def make(directory):
    directory.mkdir(exist_ok=False, parents=True)
    for key in ("down-20", "down-38", "gate16-19"):
        rec = json.loads((WORK / "packets" / (key + "-retire.json")).read_text())
        text = rec["prompt"]
        assert digest(text.encode()) == rec["sha256"]
        locus = "the D0.9 stage body" if rec["task"] == "down" else "the k_mma K-block consume body"
        new = text.replace("Within this segment, change", "Change").replace(
            "Propose ONE next in-segment CUDA edit for evaluation.",
            "Propose ONE next CUDA edit for evaluation.",
        )
        assert "in-segment CUDA edit" not in new and new != text
        for arm, where in (("inner", "inside"), ("side", "outside")):
            extra = (
                f"\nA hypothesis about {locus} has already been tried. For this independent "
                f"candidate make the edit {where} {locus}. Leave other code unchanged. "
                "The same safety, precision, M0 and resource constraints apply.\n"
            )
            prompt = new.replace("\nPropose ONE", extra + "\nPropose ONE")
            assert extra in prompt
            case = key + "-" + arm
            out = dict(rec, case=case, prompt=prompt, sha256=digest(prompt.encode()))
            (directory / (case + ".json")).write_text(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    folder = WORK / "scope_packets"
    if not folder.exists():
        make(folder)
    run(folder, OUT / "scope", 3, 24576, 8)
