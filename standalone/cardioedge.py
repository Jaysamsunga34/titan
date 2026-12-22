"""Synthetic waveform compiler parity check. No diagnostic or patient inference."""
from cases4 import classifier
from select_model import *
torch.manual_seed(751)
torch.set_num_threads(1)
net=classifier(1,32,12,5).eval()
t=torch.arange(1000,dtype=torch.float32)/100
def generate(batch):
    phase=t[None,:]*(.85+.5*torch.rand(batch,1))
    z=phase%1
    spikes=sum(a*torch.exp(-((z-m)/s)**2) for a,m,s in [(.1,.15,.05),(-.2,.3,.02),(1,.34,.015),(-.3,.37,.02),(.25,.62,.09)])
    return (spikes[:,None,:]*torch.randn(batch,12,1)+.02*torch.randn(batch,12,len(t))).contiguous()
cal,valid,x=generate(16),generate(8),generate(8)
dest=ROOT.parent/'release'
r=select_model(net,cal,valid,dest/'wave.titan',batch=8)
x.numpy().tofile(dest/'wave.f32')
ref=net(x).detach().numpy().reshape(-1)
raw=subprocess.check_output([ROOT/'titan',dest/'wave.titan',dest/'wave.f32'])
r['eval_nrmse']=float(np.linalg.norm(np.frombuffer(raw,np.float32)-ref)/np.linalg.norm(ref))
r['scope']='synthetic 12-channel signals, random model, compiler parity only'
(dest/'wave.json').write_text(json.dumps(r,indent=2))
print(r)
