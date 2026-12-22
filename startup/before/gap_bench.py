"""Paired end-to-end comparison on a frozen set of previously unused triples."""
import importlib.util,json,random,time,statistics
from pathlib import Path
import torch
import titan
from backend import ENV,Program
from ir import lower,optimize,reference
from tuning import DATA,validate
from holdout import Residual

OUT=DATA.parent/'performance'
spec=importlib.util.spec_from_file_location('old_selector',OUT/'before'/'tuning.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
old.DATA=DATA
old.MODEL=DATA/'ridge.json'
old.ROOT=OUT/'winners'
old.ROOT.mkdir(exist_ok=True)
SHAPES=[(32,112,160),(49,137,211),(64,224,320),(97,191,283),
        (128,288,384),(192,256,512),(256,384,320)]
clock=time.perf_counter_ns

FINAL=[(32,144,176),(53,149,203),(64,192,352),(101,213,311),
       (128,320,448),(192,288,416),(256,352,512)]

def previous(net,x):
    before,w=lower(net,x)
    graph,trace=optimize(before,w,titan.PASSES)
    def build(tile,pack,rows=1):
        return Program(before,graph,w,trace,True,tile,pack,None,rows)
    return old.select(build,x,reference(before,w,x),graph)

@torch.inference_mode()
def run(final=True):
    torch.manual_seed(6207)
    torch.set_num_threads(1)
    rng=random.Random(6207)
    cases=[]
    for shape in (FINAL if final else SHAPES):
        m,k,n=shape
        for family in ('linear','mlp','residual'):
            net=Residual(k,n)
            if family=='linear': net=torch.nn.Sequential(torch.nn.Linear(k,n))
            if family=='mlp': net=net.layers
            net.eval()
            x=torch.randn(m,k)
            y=net(x)
            methods={'eager':lambda net=net,x=x:net(x)}
            details={'eager':{}}
            for name in ('previous','current'):
                start=clock()
                p=previous(net,x) if name=='previous' else titan.compile(net,(x,),opt_level=3)
                setup=clock()-start
                err=validate(p,x,y)
                methods[name]=lambda p=p,x=x:p(x)
                details[name]=dict(schedule=p.schedule,setup_ns=setup,scratch=p.bytes,hit=p.hit,error=err)
            methods['bound']=p.bind(x)
            details['bound']=details['current']
            cases.append((shape,family,methods,details))
            print('verified',shape,family,p.schedule,err,flush=True)
    with (OUT/('final.jsonl' if final else 'fresh.jsonl')).open('w') as f:
        for repeat in range(3):
            rng.shuffle(cases)
            for shape,family,methods,details in cases:
                names=list(methods)
                samples={name:[] for name in names}
                for i in range(120):
                    rng.shuffle(names)
                    for name in names:
                        fn=methods[name]
                        start=clock()
                        fn()
                        elapsed=clock()-start
                        if i>=20:samples[name].append(elapsed)
                for name,v in samples.items():
                    print(json.dumps(dict(env=ENV,torch=torch.__version__,threads=1,seed=6207,
                        shape=shape,family=family,method=name,repeat=repeat,ns=v,
                        median=statistics.median(v),p95=sorted(v)[94],**details[name])),file=f)
                f.flush()
            print('round',repeat,flush=True)

if __name__=='__main__': run()
