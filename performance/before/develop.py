from tuning import workload,validate,measure
import torch,titan
torch.set_num_threads(1)
torch.manual_seed(71)
for shape in [(32,64,128),(64,127,95),(128,256,256),(8,64,128),(32,31,17)]:
    net,x=workload(shape,'linear')
    ref=net(x).detach()
    for s in [(16,True),(32,True),(8,True,8),(16,True,4),(16,True,8),(24,True,4),(32,True,2)]:
        p=titan.compile(net,(x,),opt_level=2,schedule=s)
        validate(p,x,ref)
        print(shape,s,measure(p.bind(x),65),flush=True)
