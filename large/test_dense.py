"""Validate graph selection without requiring a visible Metal device."""
import sys
sys.path.insert(0,'.')
import ir,metal_backend
from hardware.compare import torch,nn,Residual,titan
x=torch.randn(19,37)
def get(net):
    g,w=ir.lower(net.eval(),x)
    g,_=ir.optimize(g,w,titan.PASSES)
    return metal_backend.dense_weights(g,w)
for net in (nn.Sequential(nn.Linear(37,71),nn.ReLU()),Residual(37,71)):
    values=get(net)
    assert len(values)==len(list(net.parameters()))
    for a,b in zip(values,net.parameters()):
        torch.testing.assert_close(a,b)
for net in (nn.Sequential(nn.Linear(37,71)),nn.Sequential(nn.Linear(37,71,bias=False),nn.ReLU())):
    try:get(net)
    except ValueError:continue
    raise AssertionError('Unsupported graph accepted')
metal_backend.dense_bridge()
print('Graph matching, rejection, weight order and native bridge loading passed')
