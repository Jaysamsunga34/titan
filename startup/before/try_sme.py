import torch,titan
from tuning import workload,validate,measure
torch.set_num_threads(1)
torch.manual_seed(91)
with torch.inference_mode():
    for shape in [(32,64,128),(64,127,95),(128,256,256),(33,27,41),(96,161,239)]:
        for family in ['linear','mlp']:
            net,x=workload(shape,family)
            ref=net(x)
            p=titan.compile(net,(x,),opt_level=2,schedule=(32,True,32))
            print(shape,family,validate(p,x,ref),measure(p.bind(x)),measure(lambda:p(x)),measure(lambda:net(x)),flush=True)
