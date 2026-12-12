"""One editable loop policy. Construct from the current CUDA source, no result data."""

import re
from concurrent.futures import ThreadPoolExecutor

from common import OUT, TASKS, WORK, source, write_csv
from compile import build


def trials():
    # Unique literal 3-stage K loop of each Down prefix.
    for n in [40, 42, 43, 56, 57]:
        src = source(TASKS["down"], n).read_text()
        (match,) = re.finditer(
            r"^#pragma unroll(?: 1)?(?=\n    for \(int s = 0; s < 3; \+\+s\))", src, re.M
        )
        for depth in (1, 2, 3):
            if match[0] == f"#pragma unroll {depth}" or depth == 3 and match[0] == "#pragma unroll":
                continue
            path = WORK / "variants" / f"d{n}_u{depth}.cu"
            path.parent.mkdir(exist_ok=True)
            path.write_text(src[: match.start()] + f"#pragma unroll {depth}" + src[match.end() :])
            yield (n, depth, path)


if __name__ == "__main__":
    requests = list(trials())
    with ThreadPoolExecutor(4) as pool:
        rows = [
            dict(parent=f"d{n}", name=p.stem, unroll=u, **r)
            for (n, u, p), r in zip(requests, pool.map(build, [t[2] for t in requests]))
        ]
    write_csv(OUT / "variants.csv", rows)
