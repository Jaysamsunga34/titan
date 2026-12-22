import torch,time,tempfile
from pathlib import Path
import backend,tuning,titan,sme
from holdout import Residual
clock=time.perf_counter
torch.set_num_threads(1)
torch.manual_seed(13)
t=clock(); print('probe',sme.available(),1000*(clock()-t))
original=backend.Program
class Profile(original):
    def __init__(self,*args):
        t=clock()
        super().__init__(*args)
        print(self.schedule, 'total/clang/load/pack', *(round(v,2) for v in ((clock()-t)*1000,self.compile_ms,self.load_ms,self.emit_pack_ms)))
titan.Program=Profile
with tempfile.TemporaryDirectory() as tmp,torch.inference_mode():
    backend.ROOT=tuning.ROOT=Path(tmp)
    for m,k,n in [(32,64,128),(128,256,256)]:
        net=Residual(k,n).eval()
        x=torch.randn(m,k)
        t=clock()
        p=titan.compile(net,(x,),opt_level=3,retune=True)
        print(m,'full/search',(clock()-t)*1000,p.search_ms)
