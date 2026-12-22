from backend import ROOT
from test_titan import Shared
import torch,titan,subprocess
x=torch.randn(5,5)
p=titan.compile(Shared().eval(),(x,),opt_level=2)
src=ROOT/'check.cpp'
src.write_text(p.source.read_text()+f'''
int main(){{
 float x[25]={{1}},out[25],s[{p.scratch}];
 run(x,nullptr,out,s);
 return out[0]!=2;
}}''')
subprocess.run(['clang++','-std=c++17','-fsanitize=address,undefined','-fno-sanitize-recover=all',str(src),'-o',str(ROOT/'check')],check=True)
subprocess.run([str(ROOT/'check')],check=True)
