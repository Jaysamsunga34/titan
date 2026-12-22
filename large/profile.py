import sys, time, statistics
sys.path.insert(0,'.')
from hardware.compare import *
torch.set_num_threads(1)
torch.manual_seed(90)
for m,k,n in [(384,512,512),(641,391,569),(896,768,768)]:
    x=torch.randn(m,k)
    net=nn.Sequential(nn.Linear(k,n),nn.ReLU()).eval()
    with torch.inference_mode():
        ref=net(x)
        for config in ['torch',(16,True,4),(16,True,6),(12,True,8),(8,True,6)]:
            fn=net if config=='torch' else titan.compile(net,(x,),opt_level=2,schedule=config)
            torch.testing.assert_close(fn(x),ref,atol=1e-5,rtol=1e-4)
            ts=[]
            for i in range(22):
                t=time.perf_counter_ns();fn(x);ts.append((time.perf_counter_ns()-t)/1000)
            print(m,k,n,config,round(statistics.median(ts[4:]),2),flush=True)
