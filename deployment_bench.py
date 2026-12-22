"""Time from Python launch to the first emitted result marker, then warm calls."""
import sys,time
clock=time.perf_counter_ns
shapes=[(32,152,248),(67,167,241),(112,208,376),(176,304,456),(256,400,560)]
cases=[(s,f) for s in shapes for f in ('linear','mlp','residual')]

def child(index,mode,rep):
    start=clock()
    import torch
    torch.set_num_threads(1)
    imported=clock()
    from torch import nn
    class Residual(nn.Module):
        def __init__(self,k,n):
            super().__init__()
            self.layers=nn.Sequential(nn.Linear(k,n),nn.ReLU(),nn.Linear(n,k))
        def forward(self,x):
            return x+self.layers(x)
    (m,k,n),family=cases[index]
    seed=41900+index*10+rep
    torch.manual_seed(seed)
    with torch.inference_mode():
        model=Residual(k,n)
        if family=='linear':model=nn.Sequential(model.layers[0])
        if family=='mlp':model=model.layers
        model.eval()
        x=torch.randn(m,k)
        ready=clock()
        if mode=='wheel':
            import titan_m5
            loaded=clock()
            fn=titan_m5.compile(model,(x,))
        else:
            loaded=ready
            fn=model
        bound=clock()
        y=fn(x)
        first=clock()
        print('ready',flush=True)
        ref=model(x)
        torch.testing.assert_close(y,ref,atol=1e-5,rtol=1e-4)
        err=(ref-y).abs().max().item()
        ns=[]
        for i in range(240):
            t=clock();fn(x);duration=clock()-t
            if i>=40: ns.append(duration)
        import json
        print(json.dumps(dict(index=index,seed=seed,rep=rep,mode=mode,shape=[m,k,n],family=family,
            torch=torch.__version__,python=sys.version.split()[0],threads=1,torch_ns=imported-start,
            model_ns=ready-imported,import_ns=loaded-ready,bind_ns=bound-loaded,call_ns=first-bound,
            first_ns=first-ready,error=err,ns=ns)))

def run():
    import json,subprocess,random,os,tempfile
    from pathlib import Path
    root=Path(__file__).resolve().parent
    target=root/'build/installed'
    assert (target/'titan_m5/kernel.dylib').is_file()
    assert (target/'titan_m5/__init__.pyc').is_file()
    rng=random.Random(41900)
    with (root/'deployment/samples.jsonl').open('w') as file:
        for rep in range(3):
            ids=list(range(len(cases)))
            rng.shuffle(ids)
            for i in ids:
                modes=['eager','wheel']
                rng.shuffle(modes)
                for mode in modes:
                    with tempfile.TemporaryDirectory() as tmp:
                        env=dict(os.environ,PATH='/nonexistent',HOME=tmp,OMP_NUM_THREADS='1')
                        cmd=[sys.executable,'-IB',str(root/'deployment_bench.py'),str(i),mode,str(rep),str(target)]
                        start=clock()
                        with subprocess.Popen(cmd,cwd=tmp,env=env,stdout=subprocess.PIPE,text=True) as proc:
                            marker=proc.stdout.readline()
                            launch=clock()-start
                            assert marker.strip()=='ready',marker
                            row=json.loads(proc.stdout.readline())
                            assert proc.wait()==0
                        print(json.dumps(dict(**row,launch_ns=launch)),file=file,flush=True)
                print('pair',rep,i,flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:
        sys.path.insert(0,sys.argv[4])
        child(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
    else:run()
