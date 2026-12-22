"""Pair one structural change with correctness, memory and latency."""
import json
import torch
import titan
from test_titan import Fold,Bias
from tuning import DATA,measure,validate
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(17)
x=torch.randn(5,5)
deep=nn.Sequential(nn.Linear(5,37),nn.ReLU(),nn.Linear(37,13),nn.ReLU(),nn.Linear(13,5))
with (DATA/'ablate.jsonl').open('w') as file,torch.inference_mode():
    for name,net in [('dead',Fold()),('fold',Fold()),('fuse',Bias()),('reuse',deep),('tile',deep),('pack',deep)]:
        net.eval()
        y=net(x)
        for enabled in (False,True):
            tile=16 if name=='pack' or (name=='tile' and enabled) else 0
            p=titan.compile(net,(x,),opt_level=1,disable=[] if enabled else [name],
                            schedule=(tile,name=='pack' and enabled))
            error=validate(p,x,y)
            print(json.dumps(dict(name=name,enabled=enabled,error=error,bytes=p.bytes,
                slots=len(set(s[0] for s in p.layout.values())),ns=measure(lambda:p(x),201),
                ir=p.explain(),code=p.source.read_text())),file=file)
