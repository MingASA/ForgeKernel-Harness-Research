"""Independent full, unmodified Torch C++ entrypoint check, paired eager calls."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import torch
import down
import leaderboard as lb

torch.set_num_threads(4)
os.environ.update(MAX_JOBS='1',TORCH_CUDA_ARCH_LIST='9.0a')
p=json.loads(Path("plan.json").read_text())


def emit(**row):
    print(json.dumps(row),flush=True)


def load(filename,stable,stage):
    os.environ["FK_STABLE_CUDA_NAME"]=stable
    start=time.monotonic()
    fn=lb.load_cuda_entry(Path(filename),"run")
    emit(kind='load',stage=stage,filename=filename,stable=stable,seconds=time.monotonic()-start)
    return fn


def worker(args):
    subprocess.run([sys.executable,'-u','bench.py',*args],check=True)


def trial(fns,seed,m):
    data=down.make_inputs({"M":m},"random",seed,"cuda:0")
    args=tuple(data.values())
    original=[x.clone() for x in args]
    ref=down.reference_fp32(**data)
    rng=random.Random(seed+m)
    names=list(fns)
    rng.shuffle(names)
    for name in names:
        y=fns[name](*args)
        e=down.cosine_error(y,ref)
        assert e is not None and e<=down.COSINE_LIMIT
        for _ in range(8):
            fns[name](*args)
        emit(kind='check',name=name,seed=seed,m=m,ok=True,first=e)
    torch.cuda.synchronize()
    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    times={k:[] for k in names}
    for _ in range(p['samples']):
        rng.shuffle(names)
        for name in names:
            fn=fns[name]
            for _ in range(p['calls']):
                fn(*args)
            begin.record()
            for _ in range(p['calls']):
                out=fn(*args)
            end.record()
            end.synchronize()
            times[name].append(round(begin.elapsed_time(end)*1000/p['calls'],5))
    for name,ts in times.items():
        assert down.cosine_error(fns[name](*args),ref)<=down.COSINE_LIMIT
        emit(kind='times',m=m,seed=seed,name=name,us=statistics.median(ts),raw=ts)
    assert all(torch.equal(x.view(torch.uint8),y.view(torch.uint8)) for x,y in zip(original,args))
    return data


if len(sys.argv)>1:
    load(*sys.argv[1:])
else:
    assert torch.cuda.device_count()==1 and "H200" in torch.cuda.get_device_name(0)
    emit(kind="start",device=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
         nvcc=subprocess.check_output(["nvcc","--version"],text=True).splitlines()[-1])
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(worker,[(name+".cu","1","cold") for name in p['cases']]))
    # Independent processes. Both alias sources are byte-identical to the cold build.
    worker(["alias1.cu","1","rename_stable"])
    worker(["alias2.cu","0","rename_default"])
    worker(["alias2.cu","0","no_rename_default"])
    fns={k:load(k+'.cu','1','benchmark') for k in p['cases']}
    # Hold the last inputs until the next allocation so pointer caching never aliases.
    last=None
    for seed in p['seeds']:
        for m in (8,128,1024):
            last=trial(fns,seed,m)
    emit(kind="complete")
