import torch, random, time, json, statistics
import titan
from tuning import workload,validate
torch.set_num_threads(1)
torch.manual_seed(91)
rng=random.Random(91)
with torch.inference_mode(),open('performance/profile.jsonl','w') as f:
    for shape in [(32,64,128),(64,127,95),(128,256,256)]:
        net,x=workload(shape,'linear')
        p=titan.compile(net,(x,),opt_level=2,schedule=(16,True,4))
        y=net(x)
        validate(p,x,y)
        dst=torch.empty_like(y)
        ops={'eager':lambda:net(x),'end':lambda:p(x),'native':p.bind(x),'bind':lambda:p.bind(x),'copy':lambda:dst.copy_(y)}
        names=list(ops)
        samples={k:[] for k in names}
        for j in range(220):
            rng.shuffle(names)
            for name in names:
                fn=ops[name]; t=time.perf_counter_ns(); fn(); dt=time.perf_counter_ns()-t
                if j>=20:samples[name].append(dt)
        print(shape,{k:statistics.median(v) for k,v in samples.items()})
        print(json.dumps(dict(shape=shape,ns=samples)),file=f)
