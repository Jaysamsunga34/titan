import sys,time,os,json,random,statistics,tempfile,shutil,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
shapes=[(32,128,208),(59,173,229),(88,216,344),(144,312,472),(240,392,528)]
def network(kind,k,h):
    import torch
    from torch import nn
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers=nn.Sequential(nn.Linear(k,h),nn.ReLU(),nn.Linear(h,k))
        def forward(self,x):
            return x+self.layers(x)
    if kind==0:return nn.Sequential(nn.Linear(k,h))
    if kind==1:return Residual().layers
    return Residual()

def eager(kind,k,h):
    import torch
    torch.set_num_threads(1)
    with torch.inference_mode():
        with torch.device('cpu'):
            net=network(kind,k,h)
        net.load_state_dict(torch.load('weights.pt',weights_only=True),assign=True)
        net.eval()
        x=torch.from_file('input.f32',size=os.path.getsize('input.f32')//4,dtype=torch.float32).view(-1,k)
        y=net(x)
        sys.stdout.buffer.write(y.numpy().tobytes())
        sys.stdout.buffer.flush()
        for _ in range(40):net(x)
        ns=[]
        for _ in range(200):
            t=time.perf_counter_ns(); net(x); ns.append(time.perf_counter_ns()-t)
        print(*ns,sep='\n',file=sys.stderr)

def run():
    import torch,numpy as np
    from export_model import export
    torch.set_num_threads(1)
    rng=random.Random(319)
    jobs=[(s,i) for s in shapes for i in range(3)]
    with (here/'samples.jsonl').open('w') as log:
        for rep in range(3):
            rng.shuffle(jobs)
            for (m,k,h),kind in jobs:
                seed=50000+10*m+kind+rep*5000
                torch.manual_seed(seed)
                model=network(kind,k,h).eval()
                x=torch.randn(m,k)
                with tempfile.TemporaryDirectory() as d:
                    folder=Path(d)
                    export(model,x,folder/'model.titan')
                    torch.save(model.state_dict(),folder/'weights.pt')
                    x.numpy().tofile(folder/'input.f32')
                    fresh=folder/'titan'
                    shutil.copyfile(here/'titan',fresh)
                    fresh.chmod(0o755)
                    commands={'new':[str(fresh),'model.titan','input.f32','--bench'],
                              'installed':[str(here/'titan'),'model.titan','input.f32','--bench'],
                              'eager':[sys.executable,'-IB',str(here/'benchmark.py'),str(kind),str(k),str(h)]}
                    order=list(commands);rng.shuffle(order)
                    records={};outputs={}
                    for name in order:
                        env={'PATH':'/nonexistent','HOME':d,'OMP_NUM_THREADS':'1'}
                        start=time.perf_counter_ns()
                        with subprocess.Popen(commands[name],cwd=d,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as p:
                            data=p.stdout.read(4*m*(k if kind else h))
                            first=time.perf_counter_ns()-start
                            err=p.stderr.read()
                            if p.wait()!=0: raise RuntimeError(err)
                        ns=list(map(int,err.split()))
                        assert len(ns)==200
                        outputs[name]=np.frombuffer(data,dtype=np.float32)
                        records[name]=dict(first=first,ns=ns,median=statistics.median(ns),p95=sorted(ns)[189])
                    a,b=outputs['new'],outputs['eager']
                    np.testing.assert_array_equal(a,outputs['installed'])
                    assert np.isfinite(a).all() and np.isfinite(b).all()
                    np.testing.assert_allclose(a,b,rtol=1e-4,atol=1e-5)
                    error=np.abs(a-b)
                    print(json.dumps(dict(shape=[m,k,h],family=['linear','mlp','residual'][kind],seed=seed,rep=rep,
                        torch=torch.__version__,size=len(b),max_abs=float(error.max()),squared=float(np.sum(error.astype(float)**2)),
                        relative=float((error/np.maximum(np.abs(b),1e-5)).max()),**records)),file=log,flush=True)
                    if rep==0 and kind==2 and m==32:
                        for file in ('input.f32','model.titan'):shutil.copyfile(folder/file,here/file)
                        (here/'expected.f32').write_bytes(a.tobytes())
            print('finished',rep,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:eager(*map(int,sys.argv[1:]))
    else:run()
