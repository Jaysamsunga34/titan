"""Reproducible task-level evaluation on scikit-learn's local digits data."""
import json,sys,subprocess,tempfile
from pathlib import Path
import numpy as np
import torch
from cases4 import classifier
from export_cnn import export_cnn
torch.manual_seed(174)
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
d=root/'v4'
if len(sys.argv)>1:
    a=np.loadtxt(sys.argv[1],delimiter=',')
    X,y=a[:,:64],a[:,64]
else:
    from sklearn.datasets import load_digits
    X,y=load_digits(return_X_y=True)
assert X.shape==(1797,64)
x=torch.tensor(X,dtype=torch.float32).reshape(-1,1,8,8)/16
labels=torch.tensor(y,dtype=torch.long)
train,cal,test=torch.randperm(len(x)).split([1309,128,360])
net=classifier()
opt=torch.optim.AdamW(net.parameters(),lr=.003)
for epoch in range(16):
    for ids in train[torch.randperm(len(train))].split(64):
        opt.zero_grad()
        loss=torch.nn.functional.cross_entropy(net(x[ids]),labels[ids])
        loss.backward()
        opt.step()
    print(epoch,loss.item(),flush=True)
net.eval()
torch.save(net.state_dict(),d/'digits.pt')
with torch.no_grad(),tempfile.TemporaryDirectory() as tmp:
    f=Path(tmp)/'input'
    x[test].numpy().tofile(f)
    ref=net(x[test]).numpy()
    metrics={}
    for mode in ('torch','fp','dynamic','static'):
        if mode=='torch':y=ref
        else:
            path=d/('digits-'+mode+'.titan')
            export_cnn(net,x[cal][:1],path,mode!='fp',calibration=x[cal] if mode=='static' else None)
            y=np.frombuffer(subprocess.check_output([root/'titan',path,f]),np.float32).reshape(ref.shape)
        metrics[mode]=dict(correct=int((y.argmax(1)==labels[test].numpy()).sum()),total=len(test),
            changes=int((y.argmax(1)!=ref.argmax(1)).sum()),max_error=float(abs(y-ref).max()),
            nrmse=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)))
    print(metrics)
    (d/'digits.json').write_text(json.dumps(metrics,indent=2))
    x[test[:5]].numpy().tofile(d/'digits.f32')
    (d/'labels.txt').write_text(str(labels[test[:5]].tolist()))
