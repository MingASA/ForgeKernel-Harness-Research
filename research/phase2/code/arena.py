"""One role, multiple decision budgets. Individual turns stored before interpretation."""
import concurrent.futures as cf
import json,random,re,time
from panel import features,keymap,MS,SEEDS,times,R
from live import generate,MODEL
MODES=['blind','compiler','batch','high']
def public(rep,mode,acquired):
    table=times(SEEDS[:1])
    mapping=keymap(rep)
    meta=features()
    boosts=mode!='blind'
    lines=[]
    for k,n in mapping.items():
        known=k.endswith('B') or k in acquired
        if not known and not boosts:continue
        line=k+' '+str(meta[n]['info'])
        if known:line+=' measured(us) '+str([round(table[n,SEEDS[0],m],3) for m in MS])
        lines.append(line)
    return '\n'.join(lines)
def prompt(rep,mode,acquired):
    quota=4-len(acquired)
    schedule=('One batch only. Order by priority.' if mode=='batch' else 'You may order a batch of any size or request just one, observe its timings then decide again.')
    return f"""You allocate H200 experiments for a quantized MoE down kernel. Five independent anonymous implementations A-E have the same interface. Choose one final implementation to minimize the geometric mean latency across M=8,128,1024. The harness keeps the fastest measured geometric mean automatically.
Suffix B is measured baseline, a rolled 3-stage loop with parallel redundant prefix work. S replaces the prefix with a cooperative one-warp scan. U fully unrolls the stage loop. X applies both S and U directly on that parent. All use 256 threads. Codes like AS or EU cost one test each. No assumptions on the sign or transferability of a change. Resource entries are [registers/thread, spill stores+loads bytes, code bytes] for the M=8/128 path and M=1024 path, respectively.
{public(rep,mode,acquired)}
Already bought {acquired}. Remaining quota {quota} distinct unmeasured tests. {schedule} You may stop early if gains seem unlikely. Do not buy a baseline. Respond with only JSON like {{"buy":["AS","EU"],"why":"one short sentence"}} using your own choices. Empty buy means stop."""
def parse(answer,seen):
    obj=json.loads(re.sub(r'^```(?:json)?\s*|\s*```$','',answer.strip()))
    picks=obj['buy']
    if not isinstance(picks,list) or len(picks)>4-len(seen) or len(set(picks))!=len(picks):raise ValueError()
    if any(not re.fullmatch('[A-E][USX]',k) or k in seen for k in picks):raise ValueError()
    return picks
def session(item):
    mode,rep=item
    dest=R/'arena'/f'{mode}-{rep}.jsonl'
    if dest.exists():return
    bought=[]
    with dest.open('x') as f:
        while len(bought)<4:
            req=dict(model=MODEL,max_tokens=512,thinking={'type':'disabled'},messages=[{'role':'user','content':prompt(rep,mode,bought)}])
            if mode=='high':req.update(max_tokens=4096,thinking=dict(type='enabled',budget_tokens=4095),output_config=dict(effort='high'))
            rec=dict(mode=mode,rep=rep,request=req,start=time.time(),before=bought.copy(),buy=[])
            try:
                rec.update(generate(req))
                rec['buy']=parse(rec['answer'],bought)
            except Exception as exc:rec['error']=type(exc).__name__
            rec['seconds']=time.time()-rec['start']
            print(mode,rep,rec['buy'],rec.get('error',''),round(rec['seconds'],2),flush=True)
            f.write(json.dumps(rec)+'\n');f.flush()
            bought.extend(rec['buy'])
            if not rec['buy'] or mode=='batch':break
if __name__=='__main__':
    (R/'arena').mkdir(exist_ok=True)
    jobs=[(m,i) for i in range(8) for m in MODES]
    random.Random(81624).shuffle(jobs)
    with cf.ThreadPoolExecutor(4) as pool:list(pool.map(session,jobs))
