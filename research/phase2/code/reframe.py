"""Exploratory representation x objective intervention. No timing observations beyond B."""

from arena import cf, random, session

if __name__ == "__main__":
    jobs = [
        (m, j)
        for j in range(100, 116)
        for m in ("abs", "delta", "abs_adv", "delta_adv")
    ]
    random.Random(74166).shuffle(jobs)
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(session, jobs))
