from cnn_cases import case
from export_cnn import ResidualBlock
from torch import nn

def classifier(dim=2,c=24,inputs=1,classes=10):
    C,B,P,G=(nn.Conv2d,nn.BatchNorm2d,nn.MaxPool2d,nn.AdaptiveAvgPool2d) if dim==2 else (nn.Conv1d,nn.BatchNorm1d,nn.MaxPool1d,nn.AdaptiveAvgPool1d)
    return nn.Sequential(C(inputs,c,3,padding=1),B(c),nn.ReLU(),ResidualBlock(c,dim),P(2),
                         C(c,c*2,3,padding=1),B(c*2),nn.ReLU(),ResidualBlock(c*2,dim),
                         G(1),nn.Flatten(),nn.Linear(c*2,classes))

cases=[case('wave-small',(2,11,401),35,49,5,False,False),
       case('wave-wide',(3,88,287),160,208,3,True,False),
       case('wave-point',(3,144,221),224,176,1,False,True),
       case('grid-small',(2,5,35,43),31,45,3,True,False),
       case('grid-wide',(1,56,28,32),112,144,3,False,False),
       case('grid-point',(2,128,24,22),224,176,1,True,True),
       ('wave-head',(2,13,319),lambda:classifier(1,41,13,9)),
       ('grid-head',(2,3,23,25),lambda:classifier(2,38,3,11))]
