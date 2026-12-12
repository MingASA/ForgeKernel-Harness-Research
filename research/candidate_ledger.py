"""Record whole candidate deliveries at ForgeKernel's own GPU submission boundary."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time


def ledger():
    return Path(os.environ["EXPERIMENT_LEDGER"])


def entries():
    path = ledger()
    if path.is_file():
        return [json.loads(line) for line in path.read_text().splitlines() if line]


def source_digest(row, archive):
    if digest := row.get("source_sha256"):
        return digest
    archived = archive / "candidates" / f"{row['round']:03d}" / "kernel.cu"
    if archived.exists():
        return hashlib.sha256(archived.read_bytes()).hexdigest()
    return None


def canonical_digest(digest):
    path = Path(__file__).with_name("candidate_source_aliases.json")
    aliases = json.loads(path.read_text()) if path.exists() else {}
    return aliases.get(digest, {}).get("canonical_sha256", digest)


def admitted_rounds(rows, archive):
    """Select candidates that passed the queue and reached the GPU job launcher."""
    admitted = {row["round"] for row in rows if row["event"] == "smoke"}
    jobs = {}
    for row in rows:
        if row["event"] not in ("admit", "verdict", "repeat") or row["round"] in admitted:
            continue
        job = row.get("job")
        if job is not None:
            jobs.setdefault(str(job), set()).add(row["round"])
    for job, rounds in jobs.items():
        logs = list(archive.glob(f"*/operators/*/.jobs/{job}/log.txt"))
        logs += [archive / "candidates" / f"{number:03d}" / "gpu.log" for number in rounds]
        if any(path.is_file() and "FK_JOB_BEGIN" in path.read_text(errors="replace").splitlines()
               for path in logs):
            admitted.update(rounds)
    return admitted


def candidate_limit():
    ceiling_file = Path(__file__).with_name("round-limit")
    return int(ceiling_file.read_text()) if ceiling_file.exists() else int(
        os.environ.get("EXPERIMENT_ROUNDS", "100")
    )


def admitted_identities(rows, archive):
    admitted = admitted_rounds(rows, archive)
    return {canonical_digest(source_digest(row, archive)) or row["round"]
            for row in rows if row["event"] == "submit" and row["round"] in admitted}


def budget_reached():
    return len(admitted_identities(entries() or [], ledger().parent)) >= candidate_limit()


def require_candidate_slots(identities, rows, archive, log_file):
    admitted = admitted_identities(rows, archive)
    needed = len(identities - admitted)
    remaining = max(0, candidate_limit() - len(admitted))
    if needed > remaining:
        message = (f"Candidate budget blocked GPU launch: {needed} new complete sources, "
                   f"{remaining} remaining. Submit a batch with at most {remaining} new sources.")
        print(f"[experiment] {message}", file=log_file, flush=True)
        raise RuntimeError(message)


def add(row):
    with ledger().open("a") as report:
        report.write(json.dumps(row) + "\n")
        report.flush()
        os.fsync(report.fileno())


def wait_for_quiet_gpu(gpu, log_file, mode):
    permit = Path(__file__).with_name("shared-probe")
    try:
        permitted_mode = permit.read_text().strip()
    except FileNotFoundError:
        permitted_mode = ""
    allow_shared_probe = mode.startswith("cmd:") and mode == permitted_mode
    require_empty = os.environ.get("EXPERIMENT_REQUIRE_EMPTY_GPU") == "1" and not allow_shared_probe
    # Other workloads can restart during a short gap with zero compute PIDs.
    shared_lock = Path("/work/cache/forge-locks/.shared-h200").is_file()
    required_samples = 16 if require_empty and not shared_lock else 3
    stable_samples = 0
    waiting_logged = False
    while stable_samples < required_samples:
        try:
            query = subprocess.run(
                ["nvidia-smi", "-i", gpu, "--query-gpu=utilization.gpu,utilization.memory",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=True, timeout=10,
            )
            utilization = tuple(int(value.strip()) for value in query.stdout.strip().split(","))
            idle = len(utilization) == 2 and max(utilization) <= 5
            if idle and require_empty:
                processes = subprocess.run(
                    ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader"],
                    capture_output=True, text=True, check=True, timeout=10,
                )
                idle = not processes.stdout.strip()
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError) as error:
            idle = False
            if log_file is not None and not waiting_logged:
                print(f"[experiment] H200 status unavailable ({type(error).__name__}); retrying admission",
                      file=log_file, flush=True)
                waiting_logged = True
        if idle:
            stable_samples += 1
        else:
            stable_samples = 0
            if log_file is not None and not waiting_logged:
                print("[experiment] H200 admission is busy; waiting for a quiet job window",
                      file=log_file, flush=True)
                waiting_logged = True
        if stable_samples < required_samples:
            time.sleep(2)
    if allow_shared_probe and log_file is not None:
        print("[experiment] admitted an explicitly selected probe on a quiet shared H200",
              file=log_file, flush=True)


def check_search_probe_budget(mode, log_file):
    if mode.startswith("cmd:python3 notes/") and budget_reached():
        message = "The full-candidate budget is complete. Close the search without launching another probe."
        print(f"[experiment] {message}", file=log_file, flush=True)
        raise RuntimeError(message)


def record_full_kernel_probe(tree, op_dir, branch, mode, log_file):
    if not os.environ.get("EXPERIMENT_LEDGER"):
        return
    archive = ledger().parent
    if mode == "all":
        source = tree / "kernel.cu"
        if source.is_file():
            identity = canonical_digest(hashlib.sha256(source.read_bytes()).hexdigest())
            rows = entries() or []
            for row in rows:
                if row["event"] == "submit" and canonical_digest(source_digest(row, archive)) == identity:
                    require_candidate_slots({identity}, rows, archive, log_file)
                    add({"event": "admit", "round": row["round"], "job": Path(log_file.name).parent.name})
                    break
        return
    if not mode.startswith("cmd:python3 notes/"):
        return
    check_search_probe_budget(mode, log_file)
    argv = shlex.split(mode.removeprefix("cmd:"))
    script = tree / argv[1]
    if not script.is_file() or not script.resolve().is_relative_to(tree.resolve()):
        return
    source = script.read_text()
    candidates = []
    for filename in full_kernel_paths(source):
        candidate = tree / filename
        if not candidate.is_file() or not candidate.resolve().is_relative_to(tree.resolve()):
            continue
        body = candidate.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        candidates.append((filename, body, digest, canonical_digest(digest)))
    if not candidates:
        return
    rows = entries() or []
    require_candidate_slots({identity for _, _, _, identity in candidates}, rows, archive, log_file)
    submissions = [row for row in rows if row["event"] == "submit"]
    by_digest = {}
    for row in submissions:
        by_digest.setdefault(canonical_digest(source_digest(row, archive)), row["round"])
    count = len(submissions)
    for filename, body, digest, identity in candidates:
        number = by_digest.get(identity)
        if number is None:
            count += 1
            number = count
            sha = subprocess.check_output(["git", "rev-parse", branch], cwd=op_dir, text=True).strip()
            folder = archive / "candidates" / f"{number:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "kernel.cu").write_bytes(body)
            (folder / "smoke.py").write_text(source)
            add({"event": "submit", "round": number, "branch": branch, "sha": sha,
                 "source_sha256": digest, "entrypoint": "full_kernel_smoke", "submitted_source": filename,
                 "decision": "full-kernel probe", "intent": f"Run complete {filename} via {argv[1]}",
                 "gpu_condition": "dedicated_preferred"})
            by_digest[identity] = number
        add({"event": "smoke", "round": number, "job": Path(log_file.name).parent.name,
             "mode": mode, "source": filename})


def full_kernel_paths(source):
    try:
        module = ast.parse(source)
    except SyntaxError:
        match = re.search(r"""load_cuda_entry\s*\(\s*['"]([^'"]+\.cu)['"]\s*,\s*['"]run['"]""", source)
        return [match[1]] if match else []
    names = {}
    for node in module.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            names.update({target.id: [node.value.value] for target in node.targets if isinstance(target, ast.Name)})
    tables = {}
    for node in module.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Tuple)):
            try:
                rows = ast.literal_eval(node.value)
            except (TypeError, ValueError):
                continue
            tables.update({target.id: rows for target in node.targets if isinstance(target, ast.Name)})
    for node in ast.walk(module):
        if not isinstance(node, (ast.For, ast.comprehension)) or not isinstance(node.iter, ast.Name):
            continue
        rows = tables.get(node.iter.id, [])
        if isinstance(node.target, ast.Name) and rows:
            names[node.target.id] = rows
        if not isinstance(node.target, (ast.Tuple, ast.List)):
            continue
        if rows and all(isinstance(row, (tuple, list)) and len(row) == len(node.target.elts) for row in rows):
            for target, column in zip(node.target.elts, zip(*rows)):
                if isinstance(target, ast.Name):
                    names[target.id] = column
    paths = {}
    for call in ast.walk(module):
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or call.func.id != "load_cuda_entry" or len(call.args) < 2
                or not isinstance(call.args[1], ast.Constant) or call.args[1].value != "run"):
            continue
        expr = call.args[0]
        values = names.get(expr.id, []) if isinstance(expr, ast.Name) else [
            node.value for node in ast.walk(expr) if isinstance(node, ast.Constant)
        ]
        for value in values:
            if isinstance(value, str) and value.endswith(".cu"):
                paths[value] = None
    return list(paths)


def evaluate_candidate(ctx, backend, branch, sha, iteration, decision):
    previous = entries() or []
    body = subprocess.check_output(["git", "show", f"{sha}:kernel.cu"], cwd=backend.workspace)
    digest = hashlib.sha256(body).hexdigest()
    identity = canonical_digest(digest)
    submitted = next((row for row in previous if row["event"] == "submit"
                      and canonical_digest(source_digest(row, ledger().parent)) == identity), None)
    repeated = False
    if submitted:
        number = submitted["round"]
        repeated = any(row["event"] == "verdict" and row["round"] == number for row in previous)
    else:
        number = 1 + sum(row["event"] == "submit" for row in previous)
        folder = ledger().parent / "candidates" / f"{number:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "kernel.cu").write_bytes(body)
        gpu_condition = "shared_low_utilization" if os.environ.get("EXPERIMENT_SHARED_GPU") == "1" else "dedicated_preferred"
        add({"event": "submit", "round": number, "forge_iteration": iteration, "branch": branch,
             "sha": sha, "decision": decision.decision_id, "intent": decision.change,
             "gpu_condition": gpu_condition, "source_sha256": digest})
    folder = ledger().parent / "candidates" / f"{number:03d}"
    try:
        result = backend.submit_gpu(branch, "all")
    except Exception as error:
        event = "repeat_error" if repeated else "delivery_error"
        add({"event": event, "round": number, "forge_iteration": iteration,
             "branch": branch, "sha": sha, "error": str(error)})
        raise
    filename = f"repeat_{backend.last_job_id}.log" if repeated else "gpu.log"
    (folder / filename).write_text(result)
    add({"event": "repeat" if repeated else "verdict", "round": number, "job": backend.last_job_id,
         "forge_iteration": iteration, "branch": branch, "sha": sha})
    return result
