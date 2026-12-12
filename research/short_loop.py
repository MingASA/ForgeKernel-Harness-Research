"""A bounded CPU action for an already correct CUDA source.

Propose one scheduling change when explicitly disabled unrolling limits a single
small literal loop. The output is a candidate for the usual judge, never a score.
No archive, model completions, subsequent versions or timing table are read.
"""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from compile import CACHE, build

SMALL = re.compile(
    r"(?m)^([ \t]*#pragma[ \t]+unroll)[ \t]+1[ \t]*\n"
    r"[ \t]*for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\2\s*<\s*([2-8])\s*;"
    r"\s*(?:\+\+\2|\2\+\+)\s*\)"
)


def perturb(src):
    sites = list(SMALL.finditer(src))
    if len(sites) != 1:
        return None
    m = sites[0]
    return src[: m.start()] + m[1] + " " + m[3] + src[src.index("\n", m.start()) :]


def resources(r):
    log = (CACHE / r["sha256"] / "build.log").read_text()
    entries = {}
    for part in re.split(r"Compiling entry function '", log)[1:]:
        fn = part.partition("'")[0]
        pairs = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", part)
        regs = re.search(r"Used (\d+) registers", part)
        if not pairs or not regs:
            return {}
        entries[fn] = (int(regs[1]), sum(int(x) + int(y) for x, y in pairs))
    return entries


def verdict(base, variant, ceilings):
    if base["rc"] or variant["rc"]:
        return "build"
    if base["cubin"] == variant["cubin"]:
        return "unchanged"
    a, b = resources(base), resources(variant)
    if not a or a.keys() != b.keys():
        return "unknown"
    if any(spill for regs, spill in b.values()):
        return "spill"
    if any(
        regs > limit
        for fn, (regs, _) in b.items()
        for pattern, limit in ceilings.items()
        if pattern in fn
    ):
        return "registers"
    return "propose"


def propose(path, ceilings):
    modified = perturb(path.read_text())
    if modified is None:
        return {"decision": "no_unique_site"}
    with TemporaryDirectory() as d:
        p = Path(d) / "kernel.cu"
        p.write_text(modified)
        base, variant = build(path), build(p)
    return {
        "decision": verdict(base, variant, ceilings),
        "base": base,
        "variant": variant,
        "resources": resources(variant),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cuda", type=Path, help="Trusted, self-contained CUDA kernel.cu")
    p.add_argument("--limits", type=json.loads, default={})
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    response = propose(a.cuda, a.limits)
    if a.output and response["decision"] == "propose":
        with a.output.open("xb") as f:
            f.write((CACHE / response["variant"]["sha256"] / "kernel.cu").read_bytes())
    print(json.dumps(response, indent=2))
