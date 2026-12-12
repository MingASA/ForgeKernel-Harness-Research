"""Re-use the audited isolated runner. Consolidate launch-only alternatives by hash."""
import json,sys,time
import gpu_run
from common import read_csv,digest, WORK, OUT
from atlas import R

def plan():
    gpu_run.OUT=OUT
    rows=[]
    for r in read_csv(R/'points.csv'):
        k,n=r['task'],int(r['archive'])
        keep={'down':[29,30,32,33,37,39,40,42,43,44,56,57],'gate16':[29,30,31,37,41]}
        if n not in keep.get(k,[]) or r['base']=='1':continue
        if k=='down' and r['value']=='2': continue
        rows.append(dict(task=k,parent_archive=n,name=f"{k[0]}{n}_u{r['value']}",sha256=r['sha']))
    files=gpu_run.plan_for('new',rows,[270011,280027,290021])
    p=json.loads(files['plan.json'])
    down=p['groups']['down']
    assert len(down)==24
    for row in down.copy():
        src=(WORK/'build'/row['source']/'kernel.cu').read_text()
        assert 'idx = blockIdx.x; idx < tt; idx += gridDim.x' in src
        assert src.split('idx = blockIdx.x; idx < tt; idx += gridDim.x')[1].count('blockIdx.x')==0
        for b in (132,264,396):
            down.append(dict(row,blocks=b,name=row['name']+f'_b{b}'))
    before=b'396 if bm==8 else 264'
    assert files['bench.py'].count(before)==1
    files['bench.py']=files['bench.py'].replace(before,b'img.r.get("blocks",396 if bm==8 else 264)')
    p['inputs']['bench.py']=digest(files['bench.py'])
    files['plan.json']=(json.dumps(p,indent=2)+'\n').encode()
    return files
if __name__=='__main__':
    files=plan()
    if '--run' in sys.argv:
        gpu_run.OUT=R
        label='fresh-'+str(int(time.time()))
        begin=time.time()
        try:gpu_run.run(files,'gpu-H200-dev2-borrow',label)
        finally:(R/'gpu'/label/'elapsed.txt').write_text(str(time.time()-begin)+'\n')
    else:
        (R/'planned.json').write_bytes(files['plan.json'])
        print('Planned',len(files),'files')
