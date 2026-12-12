"""Score-side ablations, never included in the proposal packets."""

import re
from concurrent.futures import ThreadPoolExecutor

from common import OUT, TASKS, WORK, read_csv, source, write_csv
from compile import build


def factor():
    parent = source(TASKS["down"], 43).read_text()
    patch = (WORK / "edits/long/down-21-retire-0.cu").read_text()
    old = "".join(parent.splitlines(True)[480:489])
    prefix, suffix = parent.split(old)
    assert patch.startswith(prefix) and patch.endswith(suffix)
    scan = patch[len(prefix) : -len(suffix)]
    for n in [40, 42, 43, 44, 56]:
        base = source(TASKS["down"], n).read_text()
        assert base.count(old) == 1
        for u in [1, 3]:
            for use_scan in (False, True):
                if not use_scan and (n != 44 or u == 3):
                    continue
                if use_scan and n == 43 and u == 1:
                    continue  # identical to the original model proposal
                mod = base.replace(old, scan) if use_scan else base
                new, cnt = re.subn(
                    r"^#pragma unroll(?: 1)?(?=\n    for \(int s = 0; s < 3; \+\+s\))",
                    "#pragma unroll " + str(u),
                    mod,
                    flags=re.M,
                )
                assert cnt == 1
                name = f"d{n}_u{u}" + ("_scan" if use_scan else "")
                p = WORK / "variants" / (name + ".cu")
                p.write_text(new)
                yield n, p


def main():
    rows = []
    parents = {
        r["sha256"]: int(r["archive"])
        for f in ["cubin", "extra"]
        for r in read_csv(OUT / (f + ".csv"))
    }
    for r in read_csv(OUT / "scores.csv"):
        if (
            r["mode"] not in ("live", "long")
            or r["result"] != "novel"
            or r["resource_ok"] != "True"
        ):
            continue
        rows.append(
            dict(
                task=r["task"],
                parent_archive=parents[r["parent"]],
                name=r["mode"] + "_" + r["case"],
                sha256=r["sha"],
            )
        )
    requests = list(factor())
    with ThreadPoolExecutor(4) as pool:
        for (n, p), r in zip(requests, pool.map(build, [x[1] for x in requests])):
            assert not r["rc"]
            rows.append(dict(task="down", parent_archive=n, name=p.stem, sha256=r["sha256"]))
    write_csv(OUT / "reviewed.csv", rows)


if __name__ == "__main__":
    main()
