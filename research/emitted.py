"""Entry fingerprints and static instruction counts. No dynamic attribution."""

import re
import subprocess

from common import OUT, digest, read_csv, write_csv
from compile import CACHE, NVCC
from score import functions
from short_loop import resources


def rows():
    selected = {
        f"d{r['archive']}": r
        for r in read_csv(OUT / "cubin.csv")
        if r["task"] == "down"
        and int(r["archive"]) in (29, 30, 32, 33, 37, 39, 40, 42, 43, 44, 45, 56, 57, 58)
    }
    for f in ["variants", "reviewed", "rep_checked", "transfer"]:
        for r in read_csv(OUT / (f + ".csv")):
            if r["name"].startswith("d") or "_down-" in r["name"]:
                selected[r["name"]] = r
    for name, row in sorted(selected.items()):
        sha = row["sha256"]
        root = CACHE / sha
        log = (root / "build.log").read_text()
        img = root / "device.cubin"
        sass = subprocess.check_output([NVCC.with_name("nvdisasm"), "-c", img], text=True)
        regs = resources(row)
        text = functions(sha)
        hd = digest(img.read_bytes())
        parts = re.split(r"(?m)^\s*\.section\s+\.text\.([^,]+),.*$", sass)
        count = 0
        for fn, body in zip(parts[1::2], parts[2::2]):
            if "down_kernel" not in fn:
                continue
            count += 1
            yield dict(
                name=name,
                entry=re.search("ILi(\\d+)E", fn)[1],
                sha=sha,
                cubin=hd,
                text=text[".text." + fn],
                regs=regs[fn][0],
                spill_bytes=regs[fn][1],
                c7519=sum("C7519" in line and fn in line for line in log.splitlines()),
                arrive=body.count("WARPGROUP.ARRIVE"),
                depbar=body.count("WARPGROUP.DEPBAR"),
                qgmma=body.count("QGMMA."),
                hgmma=body.count("HGMMA."),
                shuffle_up=body.count("SHFL.UP"),
            )
        assert count == 2


if __name__ == "__main__":
    write_csv(OUT / "emitted.csv", rows())
