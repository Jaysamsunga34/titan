import torch,titan,time
from holdout import Residual
from tuning import measure
torch.set_num_threads(1)
torch.manual_seed(12)
with torch.inference_mode():
    for m,k,n in [(32,64,128),(128,256,256),(97,191,283)]:
        for family in ('linear','mlp','res'):
            net=Residual(k,n)
            if family=='linear': net=torch.nn.Sequential(net.layers[0])
            if family=='mlp': net=net.layers
            net.eval()
            x=torch.randn(m,k)
            ref=net(x)
            for sched in [None,(32,True,32)]:
                t=time.perf_counter()
                p=titan.compile(net,(x,),opt_level=3,schedule=sched)
                dt=time.perf_counter()-t
                torch.testing.assert_close(p(x),ref,rtol=1e-4,atol=1e-5)
                print(m,family,type(p).__name__,round(dt*1000,3),measure(lambda:p(x)),measure(lambda:net(x)),flush=True)
