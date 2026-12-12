"""Additional section audit and a deployable source patch for the main reconstruction."""

import difflib

from common import WORK, digest, jsonl, write_csv
from elftools.elf.elffile import ELFFile
from hybrid import R, manifests


def get(sha):
    root = WORK / "build" / sha
    if not root.exists():
        root = WORK.parents[1] / "ForgeKernel-research/.artifacts/build" / sha
    return root


def sections(sha):
    with (get(sha) / "device.cubin").open("rb") as f:
        elf = ELFFile(f)
        return {
            s.name: (
                s.data_size,
                s.header["sh_flags"],
                s.header["sh_addralign"],
                digest(s.data()),
            )
            for s in elf.iter_sections()
            if s.name.startswith(
                (
                    ".text.",
                    ".nv.info.",
                    ".nv.constant",
                    ".nv.shared.",
                    ".rel.text.",
                    ".rela.text.",
                )
            )
        }


def run():
    db = manifests()
    out = []
    for z in jsonl(R / "hybrid.jsonl"):
        a, b = [db[z[k]]["source"] for k in ["small", "large"]]
        small, large, mix = sections(a), sections(b), sections(z["sha"])
        mismatches = [
            k
            for k in set(small) | set(large) | set(mix)
            if mix.get(k) != (large if "ILi24E" in k else small).get(k)
        ]
        out.append(
            dict(
                small=z["small"],
                large=z["large"],
                sections=len(mix),
                mismatch=len(mismatches),
                names=" ".join(sorted(mismatches)),
            )
        )
        if z["small"] == "d30":
            source = lambda s: (
                (get(s) / "kernel.cu").read_text().splitlines(keepends=True)
            )
            changes = difflib.unified_diff(
                source(a),
                source(z["sha"]),
                fromfile="a/kernel.cu",
                tofile="b/kernel.cu",
            )
            (R / "d30.patch").write_text("".join(changes))
    write_csv(R / "section_audit.csv", out)
    print("equal", sum(not r["mismatch"] for r in out))


if __name__ == "__main__":
    run()
