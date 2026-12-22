"""Exercise both tails under Clang sanitizers and emit assembly for review."""
import subprocess
from torch import nn
import torch
import titan
from backend import ROOT
net=nn.Sequential(nn.Linear(13,19),nn.ReLU()).eval()
x=torch.ones(17,13)
p=titan.compile(net,(x,),opt_level=2)
torch.testing.assert_close(p(x),net(x),atol=1e-5,rtol=1e-4)
assert p.schedule==(16,True,4)
src=ROOT/'blockcheck.cpp'
src.write_text(p.source.read_text()+f'''
int main(){{
 float x[17*13],out[17*19],s[{p.scratch}],weight[19*13],bias[19],packed[13*20];
 for(float &v:x) v=1;
 for(float &v:packed) v=2;
 for(float &v:bias) v=-5;
 const float *c[]={{weight,bias,packed}};
 run(x,c,out,s);
 for(float v:out) if(v!=21) return 1;
 return 0;
}}''')
subprocess.run(['clang++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all',str(src),'-o',str(ROOT/'blockcheck')],check=True)
subprocess.run([str(ROOT/'blockcheck')],check=True)
subprocess.run(['clang++','-std=c++17','-ffp-contract=off','-O2','-S',str(p.source),'-o',str(ROOT/'block.s')],check=True)
