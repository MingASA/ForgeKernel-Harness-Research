"""SM90a paired kernel-only graph replay. Run in the isolated, single-GPU container."""
import ctypes as C
import hashlib
import importlib
import json
from pathlib import Path
import random
import statistics
import time
import torch

lib = C.CDLL("libcuda.so.1")
ptr = C.c_void_p


def call(name, *args):
    err = getattr(lib, name)(*args)
    if err:
        raise RuntimeError(f"{name}: CUDA error {err}")


def emit(**row):
    print(json.dumps(row), flush=True)


class Image:
    def __init__(self, row):
        self.r=row
        self.module=ptr()
        path = Path(row["file"])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['hash']
        call('cuModuleLoad', C.byref(self.module), str(path).encode())

    def launcher(self, name, blocks, threads, smem, args):
        fn = ptr()
        call("cuModuleGetFunction",C.byref(fn),self.module,name.encode())
        if smem>48*1024:
            call("cuFuncSetAttribute",fn,8,smem)
        values = [C.c_int64(x) if isinstance(x,int) else ptr(x.data_ptr()) for x in args]
        handles = (ptr*len(values))(*[C.addressof(x) for x in values])
        def launch():
            assert values and args  # retain parameter and storage lifetimes
            call("cuLaunchKernel",fn,blocks,1,1,threads,1,1,smem,
                 ptr(torch.cuda.current_stream().cuda_stream),handles,None)
        return launch


def storage(n, dtype=torch.uint8):
    return torch.empty(n,device='cuda',dtype=dtype)


def transform(task, image, data):
    w,ws=data['weight'],data['weight_scale']
    if task=="down":
        mn=storage(384,torch.int8)
        ws2=storage(384,torch.float32)
        image.launcher('_Z6k_sminPKaPfPa',384,256,0,[ws,ws2,mn])()
        n=384*20*3*1024
        scale=storage(n)
        image.launcher('_Z5k_wstPKaS0_Phl',n//256,256,0,[ws,mn,scale,n])()
        slots=384*20*4608
        wt=storage(slots*8)
        image.launcher('_Z4k_wtPKhPhl',slots//256,256,0,[w,wt,slots])()
        return wt,scale,ws2
    wt,wm,st=storage(384*46080*32),storage(384*46080*32),storage(384*92160)
    image.launcher('_ZN2hg16transform_kernelEPKiPiPKhPh',384*46080//256,256,0,[w,wt,ws,st])()
    image.launcher('_ZN2hg20transform_mma_kernelEPKiPh',384*92160//256,256,0,[w,wm])()
    return wt,wm,st


def launch(task,img,m,data,prepared,out):
    a,offs=data["inputs"],data["offsets"]
    if task=='down':
        bm=8 if m<=128 else 24
        fn=f'_Z11down_kernelILi{bm}EEvPKhPKfS1_S1_S3_PKlP13__nv_bfloat16'
        mem=img.r["mem"][int(bm==24)]
        return img.launcher(fn,396 if bm==8 else 264,256,mem,
                            [a,data["input_scale"],*prepared,offs,out])
    wg=m==1024
    fn=('_ZN2hg4k_wgE' if wg else '_ZN2hg5k_mmaE')+'PK13__nv_bfloat16PKhS4_PKlPS0_Pi'
    wt,wm,st=prepared
    locks=storage(2048,torch.int32).zero_()
    return img.launcher(fn,528,128,37888 if wg else 28672,[a,wt if wg else wm,st,offs,out,locks])


def measure(task, images, m, seed, plan):
    start=time.monotonic()
    w=importlib.import_module(task)
    data=w.make_inputs({"M":m},"random",seed,"cuda:0")
    pristine=[x.clone() for x in data.values()]
    ref=w.reference_fp32(**data)
    prepared=transform(task,images[0],data)
    pc=[x.clone() for x in prepared]
    n=plan["calls"]
    graphs={}
    # Do not rely on a warmup output for either correctness check.
    for img in images:
        name=img.r["name"]
        out=storage(ref.shape,torch.bfloat16).fill_(float("nan"))
        execute=launch(task,img,m,data,prepared,out)
        execute()
        first=w.cosine_error(out,ref)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
            for _ in range(n):
                execute()
        out.fill_(float("nan"))
        g.replay()
        replay=w.cosine_error(out,ref)
        assert all(torch.equal(x.view(torch.uint8),y.view(torch.uint8)) for x,y in
                   zip([*data.values(),*prepared],pristine+pc))
        ok=all(v is not None and v<=w.COSINE_LIMIT for v in [first,replay])
        emit(kind='check',task=task,m=m,seed=seed,name=name,first=first,replay=replay,ok=ok)
        if ok:
            graphs[name]=(g,execute,out)
    rng=random.Random(seed+m)
    order=list(graphs)
    times={x:[] for x in order}
    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    for _ in range(plan["samples"]):
        rng.shuffle(order)
        for name in order:
            g=graphs[name][0]
            g.replay()
            begin.record()
            g.replay()
            end.record()
            end.synchronize()
            times[name].append(round(begin.elapsed_time(end)*1000/n,5))
    assert all(torch.equal(x.view(torch.uint8),y.view(torch.uint8)) for x,y in
               zip([*data.values(),*prepared],pristine+pc))
    for name,ts in times.items():
        emit(kind='times',task=task,m=m,seed=seed,name=name,us=statistics.median(ts),raw=ts)
    emit(kind='batch',task=task,m=m,seed=seed,seconds=round(time.monotonic()-start,3))


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.init()
    props=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1 and "H200" in props.name and props.multi_processor_count==132
    emit(kind="start",device=props.name,torch=torch.__version__,cuda=torch.version.cuda)
    plan=json.loads(Path("plan.json").read_text())
    with torch.cuda.stream(torch.cuda.Stream()):
        for task,rows in plan['groups'].items():
            images=[Image(r) for r in rows]
            for seed in plan['seeds']:
                for m in (8,128,1024):
                    measure(task,images,m,seed,plan)
    emit(kind='complete')
