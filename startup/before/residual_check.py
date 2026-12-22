"""Paired diagnostic ablation on already used cases, not the final cohort."""
import importlib.util,random,json,statistics,subprocess
from unittest.mock import patch
import torch
import backend,titan
from gap_bench import OUT,SHAPES,Residual,clock,validate

def load(name):
    spec=importlib.util.spec_from_file_location(name,OUT/'round1'/(name+'.py'))
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def run():
    torch.set_num_threads(1)
    torch.manual_seed(384)
    rng=random.Random(384)
    prior=load('backend')
    prior.sme=load('sme')
    with torch.inference_mode(),(OUT/'residual.jsonl').open('w') as f:
        for shape in SHAPES:
            m,k,n=shape
            net=Residual(k,n).eval()
            x=torch.randn(m,k)
            ref=net(x)
            methods={}
            for label,emit in [('separate',prior.emit),('fused',backend.emit)]:
                with patch('backend.emit',emit):
                    p=titan.compile(net,(x,),opt_level=2,schedule=(32,True,32))
                validate(p,x,ref)
                methods[label]=lambda p=p:p(x)
            samples={key:[] for key in methods}
            order=list(methods)
            for i in range(330):
                rng.shuffle(order)
                for key in order:
                    fn=methods[key]
                    t=clock()
                    fn()
                    dt=clock()-t
                    if i>=30:samples[key].append(dt)
            gain=statistics.median(samples['separate'])/statistics.median(samples['fused'])
            print(shape,gain)
            print(json.dumps(dict(shape=shape,ns=samples,speedup=gain)),file=f)
    asm=backend.ROOT/'sme.s'
    subprocess.run(['clang++','-O2','-ffp-contract=off','-mcpu=native','-std=c++17','-S',str(p.source),'-o',str(asm)],check=True)
    assert 'fmopa' in asm.read_text()

if __name__=='__main__': run()
