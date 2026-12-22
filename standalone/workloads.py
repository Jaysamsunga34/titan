from torch import nn
cases=[
 ('signal-a',(3,7,313),lambda:nn.Conv1d(7,23,7,padding=3)),
 ('signal-b',(5,21,227),lambda:nn.Sequential(nn.Conv1d(21,56,5,stride=2,padding=2),nn.ReLU())),
 ('signal-c',(4,72,155),lambda:nn.Conv1d(72,112,3,bias=False)),
 ('image-a',(3,3,37,41),lambda:nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU())),
 ('image-b',(2,18,29,33),lambda:nn.Conv2d(18,61,(3,5),stride=(2,1),padding=(1,2))),
 ('image-c',(3,80,25,23),lambda:nn.Conv2d(80,128,1)),
 ('linear',(76,187),lambda:nn.Sequential(nn.Linear(187,261))),
 ('mlp',(116,252),lambda:nn.Sequential(nn.Linear(252,412),nn.ReLU(),nn.Linear(412,252)))]
