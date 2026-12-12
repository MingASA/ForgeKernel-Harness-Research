from arena import cf, random, session

if __name__ == "__main__":
    jobs = [(m, j) for j in range(8) for m in ("long", "menu", "paired")]
    random.Random(7131).shuffle(jobs)
    with cf.ThreadPoolExecutor(3) as pool:
        list(pool.map(session, jobs))
