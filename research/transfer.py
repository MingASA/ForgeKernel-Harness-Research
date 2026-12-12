from concurrent.futures import ThreadPoolExecutor

from common import OUT, TASKS, source, write_csv
from score import BIN, functions
from short_loop import perturb, propose

LIMITS = {"down_kernelILi8E": 85, "down_kernelILi24E": 128}


def compatible(n):
    def parts(num):
        src = source(TASKS["down"], num).read_text()
        host = src.split("torch::Tensor run(")[-1]
        body = functions(BIN["down", num]["sha256"])
        return host, {s: b for s, b in body.items() if "down_kernel" not in s}

    return parts(n) == parts(42) and perturb(source(TASKS["down"], n).read_text()) is not None


def trial(n):
    r = propose(source(TASKS["down"], n), LIMITS)
    v = r["variant"]
    return dict(
        task="down",
        parent_archive=n,
        name="d%d_u3" % n,
        sha256=v["sha256"],
        decision=r["decision"],
        base_regs=r["base"]["regs"],
        regs=v["regs"],
        spill=sum(t[1] for t in r["resources"].values()),
        cpu_elapsed=v["seconds"],
    )


if __name__ == "__main__":
    new = [n for k, n in BIN if k == "down" and n < 40 and compatible(n)]
    with ThreadPoolExecutor(3) as pool:
        write_csv(OUT / "transfer.csv", pool.map(trial, new))
