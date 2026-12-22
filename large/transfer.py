"""Compare the same schedule set across operating systems on the M5."""
import json,sys,platform,statistics,time,random
sys.path.insert(0,'.')
from hardware.compare import torch,nn,titan,Residual
torch.set_num_threads(1)
torch.manual_seed(913)
rng=random.Random(913)
configs=[(16,True,4),(16,True,6),(12,True,8),(8,True,6)]
result=dict(system=platform.system(),machine=platform.machine(),torch=torch.__version__,seed=913,threads=1,configs=configs,cases=[])
for m,k,n in [(73,97,137),(168,251,321),(288,320,448),(393,399,493),(512,528,464),(619,577,633)]:
    for label,net in [('linear',nn.Sequential(nn.Linear(k,n),nn.ReLU())),('residual',Residual(k,n))]:
        net.eval()
        x=torch.randn(m,k)
        fns=[titan.compile(net,(x,),opt_level=2,schedule=c) for c in configs]
        samples=[[] for f in fns]
        with torch.inference_mode():
            ref=net(x)
            for f in fns:torch.testing.assert_close(f(x),ref,rtol=1e-4,atol=1e-5)
            for r in range(33):
                ids=list(range(len(fns)))
                rng.shuffle(ids)
                for j in ids:
                    start=time.perf_counter_ns()
                    y=fns[j](x)
                    end=time.perf_counter_ns()
                    if r>=5:samples[j].append((end-start)/1000)
        result['cases'].append(dict(shape=[m,k,n],model=label,us=samples))
print(json.dumps(result))
