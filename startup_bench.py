"""Independent model-ready first calls and randomized warm comparisons."""
import json,sys,tempfile,time,random,statistics,subprocess,importlib.util
from pathlib import Path
OUT=Path(__file__).resolve().parent/'startup'
SHAPES=[(32,120,184),(57,131,223),(80,208,336),(128,304,400),(224,368,480)]
CASES=[(s,f) for s in SHAPES for f in ('linear','mlp','residual')]
clock=time.perf_counter_ns

def snapshot(name):
    spec=importlib.util.spec_from_file_location('old_'+name,OUT/'before'/(name+'.py'))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def model(idx):
    import torch
    from torch import nn
    class Residual(nn.Module):
        def __init__(self,k,n):
            super().__init__()
            self.layers=nn.Sequential(nn.Linear(k,n),nn.ReLU(),nn.Linear(n,k))
        def forward(self,x):
            return x+self.layers(x)
    torch.manual_seed(10500+idx)
    (m,k,n),family=CASES[idx]
    net=Residual(k,n)
    if family=='linear': net=nn.Sequential(net.layers[0])
    if family=='mlp': net=net.layers
    return net.eval(),torch.randn(m,k)

def cold(idx,mode):
    import torch
    torch.set_num_threads(1)
    with torch.inference_mode(),tempfile.TemporaryDirectory() as tmp:
        net,x=model(idx)
        t=clock()
        if mode=='eager':
            y=net(x)
            row=dict(first=clock()-t,setup=0)
        else:
            import titan,backend,sme
            imported=clock()-t
            if mode=='empty':
                backend.ROOT=Path(tmp)
            start=clock()
            p=titan.compile(net,(x,),opt_level=3)
            call=clock()
            y=p(x)
            end=clock()
            assert type(p).__name__=='Shared' and p.hit==(mode=='installed')
            row=dict(first=end-start,setup=call-start,import_ns=imported,build_ms=p.compile_ms,
                     load_ms=p.load_ms,pack_ms=p.emit_pack_ms,cache=p.hit)
            torch.testing.assert_close(y,net(x),rtol=1e-4,atol=1e-5)
        print(json.dumps(dict(case=idx,mode=mode,**row)))

def compare():
    import torch,titan,backend,tuning,sme
    torch.set_num_threads(1)
    old=snapshot('titan')
    old.lower=snapshot('ir').lower
    # Use the original search with a private empty artifact and winner cache.
    # The availability check is already warm for both resident variants.
    assert sme.available()
    cases=[]
    rng=random.Random(10500)
    with torch.inference_mode(),tempfile.TemporaryDirectory() as tmp:
        root=backend.ROOT
        for idx,(shape,family) in enumerate(CASES):
            net,x=model(idx)
            ref=net(x)
            methods={'eager':lambda net=net,x=x:net(x)}
            meta={'eager':{}}
            for name in ('previous','resident'):
                backend.ROOT=tuning.ROOT=Path(tmp) if name=='previous' else root
                compiler=old if name=='previous' else titan
                t=clock()
                p=compiler.compile(net,(x,),opt_level=3)
                call=clock()
                y=p(x)
                end=clock()
                torch.testing.assert_close(y,ref,rtol=1e-4,atol=1e-5)
                assert name=='previous' or type(p).__name__=='Shared'
                methods[name]=lambda p=p,x=x:p(x)
                meta[name]=dict(first=end-t,setup=call-t,schedule=p.schedule,error=(y-ref).abs().max().item(),
                                search_ms=p.search_ms,load_ms=p.load_ms,hit=p.hit)
            cases.append((idx,methods,meta))
            print('compiled',idx,meta['previous']['setup']//1000000,meta['resident']['setup']//1000,flush=True)
        # Independent timing after all compilation has stopped.
        time.sleep(1)
        with (OUT/'warm.jsonl').open('w') as f:
            for rep in range(3):
                rng.shuffle(cases)
                for idx,methods,meta in cases:
                    samples={k:[] for k in methods}
                    names=list(methods)
                    for i in range(130):
                        rng.shuffle(names)
                        for name in names:
                            fn=methods[name]
                            t=clock();fn();elapsed=clock()-t
                            if i>=30:samples[name].append(elapsed)
                    for key,v in samples.items():
                        print(json.dumps(dict(case=idx,shape=CASES[idx][0],family=CASES[idx][1],
                            env=backend.ENV,torch=torch.__version__,method=key,rep=rep,ns=v,
                            median=statistics.median(v),p95=sorted(v)[94],**meta[key])),file=f,flush=True)
        # Measure new bindings in a settled process, with new parameter owners.
        with (OUT/'resident.jsonl').open('w') as f:
            for idx in range(len(CASES)):
                for rep in range(7):
                    net,x=model(idx)
                    start=clock()
                    p=titan.compile(net,(x,),opt_level=3)
                    call=clock();y=p(x);end=clock()
                    torch.testing.assert_close(y,net(x),rtol=1e-4,atol=1e-5)
                    print(json.dumps(dict(case=idx,rep=rep,first=end-start,setup=call-start)),file=f)

if __name__=='__main__':
    if len(sys.argv)>1:
        cold(int(sys.argv[1]),sys.argv[2])
    else:
        jobs=[(i,m) for i in range(len(CASES)) for m in ('empty','installed','eager')]
        random.Random(10500).shuffle(jobs)
        with (OUT/'cold.jsonl').open('w') as f:
            for i,m in jobs:
                result=subprocess.check_output([sys.executable,__file__,str(i),m],text=True)
                print(result.strip(),file=f,flush=True)
        compare()
