from cnn_cases import cases
from export_cnn import export_cnn
import torch,tempfile,numpy as np,subprocess
from pathlib import Path
torch.set_num_threads(1)
torch.manual_seed(301)
with tempfile.TemporaryDirectory() as tmp,torch.inference_mode():
    d=Path(tmp)
    for name,shape,make in cases:
        net=make().eval()
        x=torch.randn(shape);x.numpy().tofile(d/'x')
        ref=net(x).numpy()
        cal=torch.randn(12,*shape[1:])
        for mode in ['fp','dynamic','static']:
            export_cnn(net,x,d/'m',mode!='fp',calibration=cal if mode=='static' else None)
            p=subprocess.run(['./titan',d/'m',d/'x','--bench'],capture_output=True,check=True)
            y=np.frombuffer(p.stdout,np.float32).reshape(ref.shape)
            print(name,mode,np.median(list(map(int,p.stderr.split()))),np.linalg.norm(y-ref)/np.linalg.norm(ref))
