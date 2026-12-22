import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,backend,ir,titan
from torch import nn
torch.manual_seed(55)
out=Path('kernels.cpp').open('w')
calls=[]
for idx,(m,k,n) in enumerate([(1,37,53),(8,64,128),(32,67,97)]):
    x=torch.randn(m,k)
    net=nn.Sequential(nn.Linear(k,n),nn.ReLU()).eval()
    g,w=ir.lower(net,x)
    def arr(name,t):
        print('static const float '+name+'[]={'+','.join(float(v).hex()+'f' for v in t.detach().flatten())+'};',file=out)
    arr(f'x{idx}',x);arr(f'y{idx}',net(x))
    for level in (0,2):
        tag=f'b{idx}_{level}'
        graph,_=ir.optimize(g,w,titan.PASSES if level else set())
        layout,size=ir.plan(graph,True)
        code,constants=backend.emit(graph,w,layout,16 if level else 0,bool(level))
        print(code.replace('void run(',f'void {tag}('),file=out)
        names=[]
        for j,t in enumerate(constants):
            names.append(f'w{tag}_{j}')
            arr(names[-1],t)
        print('static const float *c'+tag+'[]={'+','.join(names)+'};',file=out)
        calls.append(f'test({m},{k},{n},{level},{tag},x{idx},c{tag},y{idx});')
print('extern "C" void test(int,int,int,int,void(*)(const float*,const float*const*,float*,float*),const float*,const float*const*,const float*);',file=out)
print('extern "C" void all(){'+''.join(calls)+'}',file=out)
