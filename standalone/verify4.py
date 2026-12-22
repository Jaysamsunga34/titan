from pathlib import Path
import torch,numpy as np,tempfile,subprocess,struct
from torch import nn
from export_cnn import export_cnn
root=Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.manual_seed(917)
def run(model,data):
    with tempfile.TemporaryDirectory() as tmp:
        x=Path(tmp)/'x'
        data.numpy().tofile(x)
        return np.frombuffer(subprocess.check_output([root/'titan',model,x]),np.float32)
with torch.inference_mode(),tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'q'
    for c,n,l in [(1,1,1),(5,17,31),(12,49,97),(67,33,128)]:
        x=torch.randn(3,c,l)
        x[0].zero_()
        cal=torch.randn(9,c,l)
        net=nn.Sequential(nn.Conv1d(c,n,1)).eval()
        export_cnn(net,x,p,True,calibration=cal)
        w=net[0].weight[:,:,0].numpy()
        sw=np.max(abs(w),axis=1)/np.float32(127)
        sx=np.float32(float(cal.abs().max())/127)
        qx=np.clip(np.rint(x.numpy()*(np.float32(1)/sx)),-128,127).astype(np.int32)
        qw=np.rint(w/sw[:,None]).astype(np.int32)
        expected=(qw@qx).astype(np.float32)*(sw[None,:,None]*sx)+net[0].bias.numpy()[None,:,None]
        np.testing.assert_array_equal(run(p,x).reshape(expected.shape),expected)
    for raw in (p.read_bytes()[:-1],p.read_bytes()+b'x',b'TITAN004'+bytes(24)):
        p.write_bytes(raw)
        assert subprocess.run([root/'titan',p,'--serve'],input=b'',capture_output=True).returncode==1
for mode in ('fp','dynamic','static'):
    path=root/'v4'/f'{mode}.titan'
    data=(root/'v4/input.f32').read_bytes()
    ref=(root/'v4'/f'{mode}.f32').read_bytes()
    def frame(b):return struct.pack('<I',len(b))+b
    raw=subprocess.check_output([root/'titan',path,'--serve'],input=frame(data)+frame(data[:len(data)//2])+frame(data))
    assert raw==frame(ref)+frame(ref[:len(ref)//2])+frame(ref)
    y=run(root/'v4'/f'digits-{mode}.titan',torch.from_numpy(np.fromfile(root/'v4/digits.f32',np.float32)))
    assert list(y.reshape(-1,10).argmax(1))==[3,2,5,7,1]
print('Static integer reference, malformed files, repeated batches and digit fixtures passed')
