"""Exercise installed deployment code, without importing the source checkout."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'build/installed'))
import torch
from torch import nn
from unittest.mock import patch
import tempfile
import titan_m5 as tm
torch.manual_seed(417)
torch.set_num_threads(1)
assert 'build/installed' in tm.__file__
def reject(exception,callback):
    try: callback()
    except exception:return
    raise AssertionError('expected rejection')
x=torch.randn(32,64)
net=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,64)).eval()
with patch('subprocess.Popen',side_effect=AssertionError('subprocess disallowed')):
    with patch.object(tm,'hardware',return_value=False):
        reject(RuntimeError,lambda:tm.compile(net,(x,)))
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'kernel.dylib').write_bytes(b'broken')
        reject(RuntimeError,lambda:tm.library(Path(tmp)))
    p=tm.compile(net,(x,))
    reject(ValueError,lambda:tm.compile(net,(x,),max_scratch=4))
    reject(ValueError,lambda:tm.compile(net,(x[:1],)))
    reject(ValueError,lambda:tm.compile(nn.Sequential(nn.Linear(64,128,bias=False)).eval(),(x,)))
    reject(ValueError,lambda:p(x.double()))
    reject(ValueError,lambda:p(x[:3]))
    y=net(-x).detach()
    del net
    torch.testing.assert_close(p(-x),y,rtol=1e-4,atol=1e-5)
print('Deployment checks passed')
