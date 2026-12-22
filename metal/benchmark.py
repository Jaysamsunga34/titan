from pathlib import Path
import sys,time,json,statistics
import torch
from torch import nn
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import titan,metal_backend,ir
torch.set_num_threads(1)
torch.manual_seed(42)
class Residual(nn.Module):
    def __init__(self,k,n):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(k,n),nn.ReLU(),nn.Linear(n,k))
    def forward(self,x):
        return self.layers(x)+x
models=[]
for m,k,n in [(33,73,113),(128,256,512),(512,512,512)]:
    for name,net in [('linear',nn.Sequential(nn.Linear(k,n),nn.ReLU())),('residual',Residual(k,n))]:
        net.eval()
        x=torch.randn(m,k)
        g,w=ir.lower(net,x)
        g,_=ir.optimize(g,w,titan.PASSES)
        src,sizes,_=metal_backend.generate(g,w,ir.plan(g,True)[0])
        assert 'threadgroup_barrier' in src and 'max(z,0.0f)' in src and src.count('kernel void')==len(sizes)//2
        (here/f'{name}-{m}.metal').write_text(src)
        models.append((name,net,x))
print('Generated six shader programs. Metal device count:',metal_backend.bridge().devices(),flush=True)
results=[]
with torch.inference_mode():
    for name,net,x in models:
        program=titan.compile(net,(x,),target='metal_tiled',opt_level=2)
        cpu=titan.compile(net,(x,),opt_level=3)
        gpu=[];wall=[];host=[]
        for i in range(110):
            if i%10==0:x=torch.randn_like(x)
            t=time.perf_counter_ns();y=program(x);elapsed=time.perf_counter_ns()-t
            t=time.perf_counter_ns();ref=cpu(x);cpu_elapsed=time.perf_counter_ns()-t
            torch.testing.assert_close(y,net(x),rtol=1e-4,atol=1e-5)
            if i>=10:
                gpu.append(program.gpu_us);wall.append(elapsed/1000);host.append(cpu_elapsed/1000)
        print(name,list(x.shape),*[statistics.median(v) for v in (gpu,wall,host)])
        results.append(dict(model=name,shape=list(x.shape),gpu_us=gpu,dispatch_us=wall,cpu_us=host))
(here/'timings.json').write_text(json.dumps(results))
