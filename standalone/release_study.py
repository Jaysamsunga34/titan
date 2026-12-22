"""Reconstruct the original training split. Split calibration in half for selection."""
from select_model import *
from cases4 import classifier
import sys
torch.set_num_threads(1)
torch.manual_seed(174)
out=ROOT.parent/'release'
if len(sys.argv)>1:
    a=np.loadtxt(sys.argv[1],delimiter=',')
    x,y=a[:,:64],a[:,64]
else:
    from sklearn.datasets import load_digits
    x,y=load_digits(return_X_y=True)
x=torch.tensor(x,dtype=torch.float32).reshape(-1,1,8,8)/16
_,cal,valid,test=torch.randperm(len(x)).split([1309,64,64,360])
model=classifier().eval()
model.load_state_dict(torch.load(ROOT/'v4/digits.pt',weights_only=True))
report=select_model(model,x[cal],x[valid],out/'digits.titan',batch=8,max_nrmse=.02,max_bytes=100000)
with tempfile.TemporaryDirectory() as tmp:
    f=Path(tmp)/'x'
    x[test].numpy().tofile(f)
    pred=np.frombuffer(subprocess.check_output([ROOT/'titan',out/'digits.titan',f]),np.float32).reshape(-1,10)
    report['correct']=int((pred.argmax(1)==y[test.numpy()]).sum())
    report['total']=len(test)
print(report)
(out/'selection.json').write_text(json.dumps(report,indent=2))
