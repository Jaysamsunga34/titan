"""Fresh-shape comparison. Build and freeze all choices before evaluation."""
import importlib.util
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import titan
from tuning import clock,ENV,validate,DATA
from ir import lower,optimize
from backend import Program

HERE=Path(__file__).resolve().parent
OUT=HERE/'research'
spec=importlib.util.spec_from_file_location('previous',OUT/'large'/'tuning.py')
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
previous.MODEL=DATA/'ridge.json'
previous.ROOT=OUT/'old-winners'
previous.ROOT.mkdir(exist_ok=True)

class Residual(nn.Module):
    def __init__(self,k,n):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(k,n),nn.ReLU(),nn.Linear(n,k))
    def forward(self,x):
        return x+self.layers(x)

def original(net,x,ref):
    before,w=lower(net,x)
    graph,trace=optimize(before,w,titan.PASSES)
    def build(tile,pack):
        return Program(before,graph,w,trace,True,tile,pack,None)
    return previous.select(build,x,ref,graph)

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.manual_seed(841)
    rng=random.Random(841)
    cases=[]
    for m,k,n in [(8,83,117),(32,96,192),(33,113,157),(64,128,257),(96,161,239),(128,192,256)]:
        for family in ('linear','mlp','residual'):
            net=Residual(k,n)
            if family=='linear': net=nn.Sequential(nn.Linear(k,n))
            if family=='mlp': net=net.layers
            net.eval()
            x=torch.randn(m,k)
            ref=net(x)
            methods={'eager':lambda net=net,x=x:net(x)}
            info={'eager':{}}
            for name in ('old2','new2','old3','new3'):
                start=clock()
                if name=='old3': p=original(net,x,ref)
                elif name=='old2': p=titan.compile(net,(x,),opt_level=2,schedule=(16,True))
                else: p=titan.compile(net,(x,),opt_level=int(name[-1]))
                elapsed=clock()-start
                error=validate(p,x,ref)
                methods[name]=lambda p=p,x=x:p(x)
                info[name]=dict(schedule=p.schedule,error=error,setup_ns=elapsed,bytes=p.bytes,hit=p.hit)
            cases.append(((m,k,n),family,methods,info))
            print('ready',m,family,flush=True)
    with (OUT/'holdout.jsonl').open('w') as out:
        for repeat in range(3):
            rng.shuffle(cases)
            for shape,family,methods,info in cases:
                names=list(methods)
                samples={name:[] for name in names}
                for i in range(120):
                    rng.shuffle(names)
                    for name in names:
                        fn=methods[name]
                        start=clock()
                        fn()
                        dt=clock()-start
                        if i>=20: samples[name].append(dt)
                for name,v in samples.items():
                    print(json.dumps(dict(shape=shape,family=family,method=name,repeat=repeat,
                        env=ENV,torch=torch.__version__,threads=1,seed=841,ns=v,
                        median=float(np.median(v)),p95=float(np.percentile(v,95)),**info[name])),file=out)
                out.flush()
            print('sampled',repeat,flush=True)

if __name__=='__main__':
    run()
