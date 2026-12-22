from pathlib import Path
import tempfile,subprocess,struct
import numpy as np
import torch
from torch import nn
from export_cnn import export_cnn
root=Path(__file__).parent.resolve()
torch.manual_seed(321)
torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
    f=Path(tmp)/'m'
    inp=Path(tmp)/'x'
    for c,n,l in [(1,1,1),(7,35,33),(64,17,31),(133,71,89)]:
        model=nn.Sequential(nn.Conv1d(c,n,1)).eval()
        model[0].weight[0].zero_()
        x=torch.randn(3,c,l)
        x[0].zero_()
        export_cnn(model,x,f,True)
        x.numpy().tofile(inp)
        y=subprocess.check_output([root/'titan',f,inp])
        got=np.frombuffer(y,np.float32).reshape(3,n,l)
        # Compute exact int32 dots independently from original weights.
        w=model[0].weight[:,:,0].numpy()
        sw=np.max(abs(w),axis=1)/np.float32(127)
        sw[sw==0]=1
        qw=np.rint(w/sw[:,None]).astype(np.int32)
        sx=np.max(abs(x.numpy()),axis=(1,2),keepdims=True)/np.float32(127)
        sx[sx==0]=1
        qx=np.rint(x.numpy()*(np.float32(1)/sx)).astype(np.int32)
        expected=(qw@qx).astype(np.float32)*(sw[None,:,None]*sx)+model[0].bias.numpy()[None,:,None]
        np.testing.assert_array_equal(got,expected)
    for raw in [f.read_bytes()[:-1],b'TITAN003'+bytes(24),f.read_bytes()+b'x']:
        f.write_bytes(raw)
        assert subprocess.run([root/'titan',f,inp],capture_output=True).returncode==1
print('Exact INT32 reference, zero scales, tails and malformed model checks passed.')
