"""Small CPU schedule study. All durations use a monotonic clock."""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import sme
import torch
from torch import nn
from backend import ENV,ROOT,digest,atomic

SPACE=[(t,p) for t in (0,8,16,32) for p in (False,True)]
HEUR=(16,True)
clock=time.perf_counter_ns
DATA=Path(__file__).resolve().parent/'results'
DATA.mkdir(exist_ok=True)
MODEL=DATA/'ridge.json'

def measure(fn,count=101):
    for _ in range(10): fn()
    samples=[]
    for _ in range(count):
        t=clock(); fn(); samples.append(clock()-t)
    return int(np.median(samples))

def validate(p,x,y):
    z=p(x)
    torch.testing.assert_close(z,y,rtol=1e-4,atol=1e-5)
    return (z-y).abs().max().item()

def features(g,s):
    tile,pack=s
    dims={v.id:v.shape for v in g}
    rows=[]
    for v in g:
        if v.op!='mm': continue
        m,n=v.shape; k=dims[v.args[0]][1]
        width=tile or 1
        rows.append([m,n,k,2*m*n*k,4*(m*k+n*k+m*n),4*k*width,n%width/width,v.relu])
    f=np.log1p(np.sum(rows,axis=0) if rows else np.zeros(8))
    return np.kron([1,*[s==q for q in SPACE]],np.r_[1,f]).tolist()

def fit(rows):
    X=np.array([features(g,s) for g,s,t in rows])
    y=np.log([t for g,s,t in rows])
    mu=X.mean(0); scale=X.std(0); scale[scale<1e-9]=1
    X=(X-mu)/scale
    beta=np.linalg.solve(X.T@X+5*np.eye(X.shape[1]),X.T@(y-y.mean()))
    return dict(env=ENV,mu=mu.tolist(),scale=scale.tolist(),beta=beta.tolist(),mean=y.mean())

def rank(g,model):
    if not model or model['env']!=ENV:
        return [HEUR]+[s for s in SPACE if s!=HEUR]
    def score(s):
        return ((np.array(features(g,s))-model['mu'])/model['scale'])@model['beta']
    return sorted(SPACE,key=score)

def select(build,x,y,g,max_scratch=None):
    t=clock()
    trained=DATA.parent/'research'/'ridge6.json'
    source=trained if trained.exists() else MODEL
    raw=source.read_bytes() if source.exists() else b''
    try:
        model=json.loads(raw) if raw else None
        order=rank(g,model)
    except (KeyError,TypeError,ValueError):
        model=None
        order=rank(g,None)
    # Keep two slots for register blocking, one for the legacy heuristic,
    # and one for the highest-ranked distinct legacy candidate.
    choices=order[:4] if model and model['env']==ENV else [HEUR]
    if x.shape[0]>=16 and any(v.trans and v.shape[1]>=16 for v in g):
        choices=[(16,True,4),(24,True,4),HEUR,next(s for s in order if s!=HEUR)]
    if x.shape[0]>=32 and any(v.trans and v.shape[1]>=32 for v in g) and sme.available():
        choices=[(32,True,32),choices[0],choices[1],choices[-1]]
    path=ROOT/(digest(repr((ENV,g,raw,choices,max_scratch,7)).encode())+'.json')
    full=choices
    if path.exists():
        cached=tuple(json.loads(path.read_text()))
        if cached in choices:
            choices=[cached]
    pool=[]
    rejected=[]
    for s in choices:
        try:
            p=build(*s)
            validate(p,x,y)
        except (AssertionError,ValueError) as exc:
            if isinstance(exc,ValueError) and 'scratch requires' not in str(exc):
                raise
            rejected.append((s,str(exc)))
            if len(choices)==1 and choices is not full:
                choices.extend(q for q in full if q!=s)
            continue
        pool.append((p,p.bind(x),[]))
    if not pool:
        raise ValueError(f"No verified schedule fits: {rejected}")
    if len(pool)>1:
        rng=random.Random(17)
        for i in range(75):
            rng.shuffle(pool)
            for _,fn,samples in pool:
                begin=clock()
                fn()
                elapsed=clock()-begin
                if i>=10:
                    samples.append(elapsed)
        pool.sort(key=lambda item:np.median(item[2]))
    p=pool[0][0]
    p.trace=p.trace+[f"rejected {s}: {reason}" for s,reason in rejected]
    atomic(path,json.dumps(p.schedule).encode())
    p.search_ms=(clock()-t)/1e6
    return p

def workload(shape,family):
    m,k,n=shape
    layers=[nn.Linear(k,n)]
    if family=='mlp': layers.extend([nn.ReLU(),nn.Linear(n,k)])
    return nn.Sequential(*layers).eval(),torch.randn(m,k)

def study(args):
    import titan
    torch.set_num_threads(1); torch.manual_seed(17)
    start=clock()
    train=[(1,37,53),(8,64,128),(32,31,17),(8,53,29),(1,96,64),(32,64,96)]
    test=[(8,47,73),(1,59,41),(32,79,101)]
    rows=[]; trials=0
    with (DATA/'trials.jsonl').open('w') as log,(DATA/'policies.jsonl').open('w') as out:
        def record(file,**data):
            print(json.dumps(dict(env=ENV,seed=17,threads=1,**data)),file=file,flush=True)
        for family,shapes in [('train',train),('linear',test),('mlp',test)]:
            if family!='train':
                model=fit(rows)
                if family=='linear':
                    training_ms=(clock()-start)/1e6
                    atomic(MODEL,json.dumps(model).encode())
            for shape in shapes[:args.groups]:
                net,x=workload(shape,family)
                y=net(x).detach()
                pool={}; costs={}; times={}
                order=SPACE.copy(); random.Random(17+trials).shuffle(order)
                seen=set()
                if family=='mlp':
                    order.extend((t,p,False) for t,p in order.copy())
                    random.Random(31+trials).shuffle(order)
                def candidate(s):
                    return titan.compile(net,(x,),opt_level=2,schedule=s[:2],max_scratch=args.scratch,
                                         disable=['fuse'] if len(s)>2 else [])
                for s in order:
                    if (trials>=args.trials or (clock()-start)>args.seconds*1e9 or
                        sum(f.stat().st_size for f in ROOT.rglob('*') if f.is_file())>args.mb*1e6):
                        print('Study limit reached'); return
                    t=clock()
                    p=candidate(s)
                    err=validate(p,x,y)
                    src=p.source.read_bytes()
                    if src in seen: continue
                    seen.add(src)
                    pool[s]=p
                    times[s]=measure(p.bind(x))
                    costs[s]=clock()-t
                    trials+=1
                    record(log,family=family,shape=shape,schedule=s,ns=times[s],cost_ns=costs[s],
                           error=err,hit=p.hit,bytes=p.bytes)
                    if family=='train': rows.append((p.graph,s,times[s]))
                if family=='train': continue
                oracle=min(times.values())
                for seed in range(args.seeds):
                    for policy in ('ridge','random','heuristic'):
                        t=clock()
                        order=rank(pool[HEUR].graph,model if policy=='ridge' else None)
                        if family=='mlp':
                            order.extend((a,b,False) for a,b in order.copy())
                        if policy=='random': random.Random(seed).shuffle(order)
                        order=[s for s in order if s in pool]
                        overhead=clock()-t
                        for cap in [1,4,8,'wall']:
                            cost=overhead; candidates=[]
                            scores=times
                            if cap=='wall':
                                # Fresh dispatch and compilation requests with populated artifact cache.
                                scores={}
                                begin=clock()
                                for s in order:
                                    if cost>=args.wall_ms*1e6: break
                                    fresh_program=candidate(s)
                                    validate(fresh_program,x,y)
                                    score=measure(fresh_program.bind(x))
                                    cost=clock()-begin+overhead
                                    if cost>args.wall_ms*1e6: break
                                    candidates.append(s)
                                    scores[s]=score
                            else:
                                candidates=order[:cap]
                                cost+=sum(costs[s] for s in candidates)
                            result=dict(family=family,shape=shape,policy=policy,ranked=order,
                                        budget=cap,tested=len(candidates),search_ns=cost,training_ms=training_ms,random_seed=seed,
                                        oracle_ns=oracle,wall_ms=args.wall_ms)
                            if candidates:
                                win=min(candidates,key=scores.get)
                                fresh=measure(pool[win].bind(x))
                                result.update(chosen=win,ns=fresh,regret=fresh/oracle-1,
                                              speedup=times[HEUR]/fresh)
                            record(out,**result)
                            if cap==1 and seed==0: print(family,shape,policy,result.get('chosen'),result.get('ns'),'ns')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key,value in dict(groups=3,trials=100,seconds=180,mb=200,seeds=3,wall_ms=15,scratch=10000000).items():
        parser.add_argument('--'+key,type=int,default=value)
    study(parser.parse_args())
