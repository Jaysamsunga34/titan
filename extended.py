import torch,random,titan
from torch import nn
torch.set_num_threads(1)
worst=relative=0
for seed in range(51):
    torch.manual_seed(seed)
    rng=random.Random(seed)
    m=[1,8,32][seed%3]
    k,h,n=[rng.randrange(2,42) for _ in range(3)]
    model=nn.Sequential(nn.Linear(k,h,bias=seed%2==0),nn.ReLU(),nn.Linear(h,n)).eval()
    x=torch.randn(m,k)
    if seed==0: x.zero_()
    if seed==1: x.fill_(-100)
    y=model(x).detach()
    for level in (0,1,2):
        z=titan.compile(model,(x,),opt_level=level)(x)
        torch.testing.assert_close(z,y,rtol=1e-4,atol=1e-5,msg=lambda s:f'{seed=} {level=} {s}')
        err=(z-y).abs()
        worst=max(worst,err.max().item())
        relative=max(relative,(err/y.abs().clamp_min(1e-5)).max().item())
print('153 comparisons, worst absolute and floored relative',worst,relative)
