from pathlib import Path
import sys,platform,statistics,time,json,copy,random
sys.path.insert(0,'.')
from hardware.compare import Residual,torch,nn,titan
mode=sys.argv[1]
assert mode in ('metal','linux')
gpu=mode=='metal'
if gpu and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
if not gpu and platform.system()!='Linux':raise RuntimeError('Linux required')
torch.manual_seed(73012)
torch.set_num_threads(1)
report=dict(platform=platform.platform(),mode=mode,torch=torch.__version__,threads=1,results=[])
shapes=[(448,384,576),(517,461,619),(704,640,480),(832,512,736),(1024,768,512),(1153,585,719)]
for m,k,n in shapes:
    for name,net in [('linear',nn.Sequential(nn.Linear(k,n),nn.ReLU())),('residual',Residual(k,n))]:
        net.eval()
        xs=[torch.randn(m,k) for _ in range(9)]
        old=titan.compile(net,(xs[0],),target='metal_tiled' if gpu else 'cpu',opt_level=2,schedule=None if gpu else (16,True,4))
        new=titan.compile(net,(xs[0],),target='metal_dense' if gpu else 'cpu',opt_level=2,schedule=None if gpu else (16,True,6))
        if gpu:
            model=copy.deepcopy(net).to('mps')
            def baseline(x):
                return model(x.to('mps')).cpu()
        else:baseline=net
        timings=[[],[],[]]
        device=[[],[]]
        errors=[0.,0.,0.]
        methods=[old,new,baseline]
        with torch.inference_mode():
            refs=[net(x) for x in xs]
            for i in range(72):
                x=xs[i%9]
                ys=[None]*3
                for j in ((0,1,2),(1,2,0),(2,0,1),(2,1,0),(1,0,2),(0,2,1))[i%6]:
                    t=time.perf_counter_ns()
                    ys[j]=methods[j](x)
                    dt=(time.perf_counter_ns()-t)/1000
                    if i>=12:
                        timings[j].append(dt)
                        if gpu and j<2:device[j].append(methods[j].gpu_us)
                if i<12 or i>=63:
                    for j,y in enumerate(ys):
                        ref=refs[i%9]
                        torch.testing.assert_close(y,ref,atol=1e-5,rtol=1e-4)
                        errors[j]=max(errors[j],(y-ref).abs().max().item())
        a,b,c=map(statistics.median,timings)
        print(name,m,k,n,*(round(v,3) for v in (a,b,c,a/b,c/b)),file=sys.stderr,flush=True)
        report['results'].append(dict(name=name,mkn=[m,k,n],us=timings,device=device,max_abs=errors,vs_old=a/b,vs_torch=c/b))
print(json.dumps(report))
