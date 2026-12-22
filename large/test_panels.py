import sys
sys.path.insert(0,'.')
from hardware.compare import torch,nn,titan,Residual
torch.manual_seed(631)
torch.set_num_threads(1)
for m,k,n in [(1,3,5),(6,11,17),(7,17,16),(49,21,29),(257,131,137)]:
    for net in (Residual(k,n),nn.Sequential(nn.Linear(k,n),nn.ReLU())):
        x=torch.randn(m,k)
        for config in [(16,True,6),(8,True,6),(12,True,8),None]:
            fn=titan.compile(net.eval(),(x,),opt_level=2,schedule=config)
            for _ in range(2):
                x=torch.randn_like(x)
                torch.testing.assert_close(fn(x),net(x),rtol=1e-4,atol=1e-5)
print('80 checks passed')
