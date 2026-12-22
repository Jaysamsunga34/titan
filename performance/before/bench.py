import json,random,time,platform,os
from collections import defaultdict
import numpy as np
import torch
from torch import nn
import titan
from tuning import DATA,ENV,workload,validate,clock

class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,64))
    def forward(self,x):
        return x+self.layers(x)

@torch.inference_mode()
def bench():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    rng=random.Random(17)
    with (DATA/'bench.jsonl').open('w') as file:
        for family in ('linear','mlp','residual'):
            for m in (1,8,32):
                net,x=workload((m,64,128),family)
                if family=='residual': net=Residual().eval()
                y=net(x)
                funcs={'eager':lambda:net(x)}
                meta={'eager':{}}
                if os.getenv('TITAN_INDUCTOR','1')=='1':
                    try:
                        t=clock()
                        compiled=torch.compile(net)
                        torch.testing.assert_close(compiled(x),y,rtol=1e-4,atol=1e-5)
                        meta['inductor']=dict(first_ms=(clock()-t)/1e6)
                        funcs['inductor']=lambda:compiled(x)
                    except Exception as exc:
                        print(family,m,'inductor unavailable',str(exc)[:300],flush=True)
                for level in range(4):
                    t=clock()
                    p=titan.compile(net,(x,),opt_level=level)
                    setup=(clock()-t)/1e6
                    err=validate(p,x,y)
                    name=f'O{level}'
                    funcs[name]=lambda p=p:p(x)
                    funcs[name+' native']=p.bind(x)
                    meta[name]=meta[name+' native']=dict(setup_ms=setup,compile_ms=p.compile_ms,
                        load_ms=p.load_ms,emit_pack_ms=p.emit_pack_ms,search_ms=getattr(p,'search_ms',0),
                        scratch=p.bytes,slots=len(set(v[0] for v in p.layout.values())),
                        error=err,schedule=p.schedule,cache_hit=p.hit)
                samples=defaultdict(list)
                keys=list(funcs)
                for j in range(230):
                    rng.shuffle(keys)
                    for key in keys:
                        fn=funcs[key]
                        t=clock(); fn(); elapsed=clock()-t
                        if j>=30: samples[key].append(elapsed)
                base=np.median(samples['eager'])
                for key,values in samples.items():
                    med=float(np.median(values)); saving=base-med
                    info=meta[key]
                    row=dict(env=ENV,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                        seed=17,threads=1,family=family,batch=m,method=key,ns=values,median=med,
                        p95=float(np.percentile(values,95)),examples_s=m*1e9/med,
                        halves=[float(np.median(v)) for v in (values[:100],values[100:])],**info)
                    if 'native' not in key:
                        row.update(speedup=base/med)
                        if saving>0 and 'setup_ms' in info:
                            row['break_even']=int(info['setup_ms']*1e6/saving)+1
                    print(json.dumps(row),file=file,flush=True)
                print(family,m,'done',flush=True)
if __name__=='__main__': bench()
