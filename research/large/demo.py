"""Compile once, drop the module and run two different inputs."""
import torch
from torch import nn
import titan

def example():
    torch.manual_seed(17)
    return nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,10)).eval(),torch.randn(8,64)

@torch.inference_mode()
def demo():
    torch.manual_seed(17)
    for batch,k,h,n in [(8,64,128,10),(1,37,53,7)]:
        model=nn.Sequential(nn.Linear(k,h),nn.ReLU(),nn.Linear(h,n)).eval()
        xs=[torch.randn(batch,k) for _ in range(2)]
        expected=[model(x) for x in xs]
        programs=[titan.compile(model,(xs[0],),opt_level=i) for i in range(4)]
        del model
        print(f'\nTITAN   {batch} × {k} → {h} → {n}')
        for level,p in enumerate(programs):
            errors=[]
            for x,ref in zip(xs,expected):
                y=p(x)
                torch.testing.assert_close(y,ref,rtol=1e-4,atol=1e-5)
                errors.append((y-ref).abs().max().item())
            print(f'O{level}   output {tuple(y.shape)}   max error {max(errors):.3g}   scratch {p.bytes} B   tile / pack {p.schedule}')
            if level<2: print(p.explain())
        print('Selected source',programs[-1].source)

if __name__=='__main__': demo()
