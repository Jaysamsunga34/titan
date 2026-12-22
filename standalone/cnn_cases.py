from torch import nn
def network(shape,hidden,out,kernel,average,point):
    C,B,M,A=(nn.Conv1d,nn.BatchNorm1d,nn.MaxPool1d,nn.AvgPool1d) if len(shape)==3 else (nn.Conv2d,nn.BatchNorm2d,nn.MaxPool2d,nn.AvgPool2d)
    k=1 if point else 3
    net=nn.Sequential(C(shape[1],hidden,kernel,padding=kernel//2,bias=False),B(hidden),nn.ReLU(),
                      (A if average else M)(2),C(hidden,out,k,padding=k//2),B(out),nn.ReLU(),
                      (M if average else A)(2),C(out,37,1))
    for bn in (net[1],net[5]):
        bn.running_mean.uniform_(-.2,.2)
        bn.running_var.uniform_(.6,1.4)
        bn.weight.data.uniform_(.8,1.2)
        bn.bias.data.uniform_(-.1,.1)
    return net
def case(name,shape,*args):
    return name,shape,lambda:network(shape,*args)
cases=[case('wave-small',(3,9,347),29,43,5,False,False),
       case('wave-wide',(2,96,263),144,192,3,True,False),
       case('wave-point',(4,128,187),256,160,1,False,True),
       case('grid-small',(2,3,33,39),27,41,3,True,False),
       case('grid-wide',(1,48,26,30),96,128,3,False,False),
       case('grid-point',(2,160,21,19),256,192,1,True,True)]
