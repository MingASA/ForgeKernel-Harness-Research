"""Emit isolated shadow alternatives for the *current* source, without measuring.

Use reviewed literal replacements. Never edit, submit or promote the active
tree. An advisory static filter is not permission to omit correctness tests.
"""

import argparse
import json
from difflib import unified_diff
from pathlib import Path

from common import digest
from edits import apply
from short_loop import perturb


def options(parent, reply=None):
    """A and B are independent only if the edits commute byte for byte."""
    variants = {}
    local = perturb(parent)
    if local is not None:
        variants["loop"] = local
    if reply:
        if reply["source"] != digest(parent.encode()):
            raise ValueError("wrong parent")
        if reply.get("stop") != "end_turn":
            raise ValueError("incomplete turn")
        proposal = apply(parent, reply["answer"])
        variants["model"] = proposal
        if local is not None:
            combined = perturb(proposal)
            if combined is not None and combined == apply(local, reply["answer"]):
                variants["both"] = combined
    return variants


def emit(src, reply, dest):
    body = src.read_bytes().decode()
    obs = json.loads(reply.read_text()) if reply else None
    results = options(body, obs)
    dest.mkdir(parents=True, exist_ok=False)
    meta = {
        "parent": digest(body.encode()),
        "turn": digest(reply.read_bytes()) if reply else None,
        "status": "unvalidated",
        "candidates": {},
    }
    for name, v in results.items():
        if v == body or digest(v.encode()) in meta["candidates"].values():
            continue
        meta["candidates"][name] = digest(v.encode())
        (dest / (name + ".cu")).write_bytes(v.encode())
        (dest / (name + ".diff")).write_text(
            "".join(
                unified_diff(
                    body.splitlines(True), v.splitlines(True), "a/kernel.cu", "b/kernel.cu"
                )
            )
        )
    (dest / "plan.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("current", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reply", type=Path)
    args = p.parse_args()
    emit(args.current, args.reply, args.output)
