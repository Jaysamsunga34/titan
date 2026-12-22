"""Independent, interleaved evaluation of the frozen policy choices."""
from collections import defaultdict
import json,random
import numpy as np
import torch
import titan
from tuning import DATA,ENV,clock,validate,workload

torch.set_num_threads(1)
torch.manual_seed(17)
rng=random.Random(391)
groups=defaultdict(list)
for line in (DATA/'trials.jsonl').read_text().splitlines():
    r=json.loads(line)
    if r['env']!=ENV:
        raise ValueError('Rerun tuning on this hardware first')
    groups[r['family'],tuple(r['shape'])].append(r)
policies=list(map(json.loads,(DATA/'policies.jsonl').read_text().splitlines()))
with (DATA/'recheck.jsonl').open('w') as file:
    for (family,shape),rows in groups.items():
        net,x=workload(shape,family)
        if family=='train': continue
        ref=net(x).detach()
        functions={}
        for r in rows:
            s=tuple(r['schedule'])
            p=titan.compile(net,(x,),opt_level=2,schedule=s[:2],disable=['fuse'] if len(s)>2 else [])
            validate(p,x,ref)
            functions[s]=p.bind(x)
        keys=list(functions)
        samples=defaultdict(list)
        for i in range(330):
            rng.shuffle(keys)
            for s in keys:
                fn=functions[s]
                t=clock(); fn(); dt=clock()-t
                if i>=30: samples[s].append(dt)
        med={s:float(np.median(v)) for s,v in samples.items()}
        for s,v in samples.items():
            print(json.dumps(dict(env=ENV,family=family,shape=shape,schedule=s,ns=v,median=med[s])),file=file)
        for policy in policies:
            if (policy['family'],tuple(policy['shape']))!=(family,shape) or 'chosen' not in policy: continue
            time=med[tuple(policy['chosen'])]
            policy.update(check_ns=time,check_regret=time/min(med.values())-1,
                          check_speedup=med[16,True]/time)
(DATA/'checked.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in policies))
