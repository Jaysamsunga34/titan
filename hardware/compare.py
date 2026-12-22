"""Paired FP32 warm inference with CPU inputs and outputs."""
from pathlib import Path
import json, platform, statistics, sys, time
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import titan, backend

class Residual(nn.Module):
    def __init__(self,k,n):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(k,n),nn.ReLU(),nn.Linear(n,k))
    def forward(self,x):
        return self.layers(x)+x

def run(mode):
    if mode=='linux' and platform.system()!='Linux':
        raise SystemExit('Linux kernel required')
    gpu=mode=='metal'
    if gpu:
        import metal_backend
        count=metal_backend.bridge().devices()
        if not count or not torch.backends.mps.is_available():
            raise SystemExit(f'Metal devices={count}, PyTorch MPS={torch.backends.mps.is_available()}')
    torch.set_num_threads(1)
    torch.manual_seed(5164)
    report=dict(mode=mode,platform=platform.platform(),machine=platform.machine(),
                hardware=backend.hardware(),torch=torch.__version__,threads=1,results=[])
    for m,k,n in [(41,79,127),(144,272,496),(528,512,544)]:
        for name,net in [('linear',nn.Sequential(nn.Linear(k,n),nn.ReLU())),('residual',Residual(k,n))]:
            net.eval()
            inputs=[torch.randn(m,k) for _ in range(10)]
            program=titan.compile(net,(inputs[0],),target='metal_tiled' if gpu else 'cpu',opt_level=2)
            if gpu:
                import copy
                model=copy.deepcopy(net).to('mps')
                def baseline(x):
                    y=model(x.to('mps')).cpu()
                    torch.mps.synchronize()
                    return y
            else:
                baseline=net
            times=[[],[]]
            err=[0.,0.]
            device=[]
            with torch.inference_mode():
                for i in range(110):
                    x=inputs[i%10]
                    outputs=[None,None]
                    for j in ((0,1) if i%2 else (1,0)):
                        fn=(program,baseline)[j]
                        t=time.perf_counter_ns()
                        y=fn(x)
                        dt=(time.perf_counter_ns()-t)/1000
                        outputs[j]=y
                        if i>=10: times[j].append(dt)
                    if gpu and i>=10: device.append(program.gpu_us)
                    ref=net(x) if gpu else outputs[1]
                    for j,y in enumerate(outputs):
                        torch.testing.assert_close(y,ref,rtol=1e-4,atol=1e-5)
                        err[j]=max(err[j],(y-ref).abs().max().item())
            a,b=map(statistics.median,times)
            report['results'].append(dict(model=name,mkn=[m,k,n],titan_us=times[0],
                pytorch_us=times[1],metal_device_us=device,max_error=err,
                titan_median_us=a,pytorch_median_us=b,titan_speedup=b/a))
            print(name,m,k,n,round(a,2),round(b,2),round(b/a,3),file=sys.stderr)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    if sys.argv[1:] not in (['linux'],['metal'],['cpu']): raise SystemExit('choose linux, metal or cpu')
    run(sys.argv[1])
