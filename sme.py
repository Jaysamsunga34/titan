"""Apple Silicon SME kernel. One 32-row input panel feeds four ZA tiles."""
from functools import lru_cache
import platform,subprocess,tempfile
from pathlib import Path

@lru_cache(None)
def available():
    if platform.system()!='Darwin' or platform.machine()!='arm64':
        return False
    from backend import ROOT,ENV,digest,atomic
    valid=digest(repr((ENV,'sme512-v1')).encode())
    marker=ROOT/(valid+'.probe')
    if marker.exists() and marker.read_text()==valid:
        return True
    with tempfile.TemporaryDirectory() as folder:
        binary=Path(folder)/'probe'
        src='''#include <arm_sme.h>
__arm_locally_streaming __arm_new("za") int width(){svzero_za();return svcntw();}
int main(){return width()!=16;}'''
        cmd=['clang++','-mcpu=native','-O2','-x','c++','-','-o',str(binary)]
        ok=subprocess.run(cmd,input=src,text=True,capture_output=True).returncode==0 and subprocess.run([binary]).returncode==0
        if ok:
            atomic(marker,valid.encode())
        return ok

def kernel(a,b,d,bias,relu,m,k,n,residual=None):
    stride=(n+31)//32*32 if isinstance(n,int) else '((cols+31)/32)*32'
    qualifier='constexpr' if isinstance(n,int) else 'const' 
    return f'''{{
 {qualifier} long M={m},K={k},N={n},S={stride};
 for(long i=0;i<M;i+=32){{
   long top=M-i<16?M-i:16, bottom=M-i>16?(M-i<32?M-i-16:16):0;
   auto u=svwhilelt_b32_s64(0L,top), v=svwhilelt_b32_s64(0L,bottom);
   // Load rows vertically, then spill horizontal K slices to the panel.
   for(long p=0;p<K;p+=16){{
     auto mask=svwhilelt_b32_s64(p,K);
     for(long r=0;r<top;r++) svld1_ver_za32(0,r,mask,{a}+(i+r)*K+p);
     for(long r=0;r<bottom;r++) svld1_ver_za32(1,r,mask,{a}+(i+16+r)*K+p);
     for(long r=0;r<16 && p+r<K;r++){{
       svst1_hor_za32(0,r,u,panel+32*(p+r));
       svst1_hor_za32(1,r,v,panel+32*(p+r)+16);
     }}
   }}
   for(long j=0;j<N;j+=32){{
     auto l=svwhilelt_b32_s64(j,N), h=svwhilelt_b32_s64(j+16,N);
     svzero_za();
     #pragma clang loop unroll_count(4)
     for(long p=0;p<K;p++){{
       auto x0=svld1_f32(u,panel+p*32),x1=svld1_f32(v,panel+p*32+16);
       auto w0=svld1_f32(l,{b}+p*S+j),w1=svld1_f32(h,{b}+p*S+j+16);
       svmopa_za32_f32_m(0,u,l,x0,w0);
       svmopa_za32_f32_m(1,u,h,x0,w1);
       svmopa_za32_f32_m(2,v,l,x1,w0);
       svmopa_za32_f32_m(3,v,h,x1,w1);
     }}
     auto z=svdup_f32(0.f);
     auto bias0={f'svld1_f32(l,{bias}+j)' if bias else 'z'};
     auto bias1={f'j+16<N?svld1_f32(h,{bias}+j+16):z' if bias else 'z'};
     {''.join(epilogue(d,t,relu,residual) for t in (0,2))}
   }}
 }}
}}'''

def epilogue(d,t,relu,residual):
    addition=f"""auto src={residual}+(i+{8*t}+r)*N+j;
       a0=svadd_f32_x(l,a0,svld1_f32(l,src));
       if(j+16<N) a1=svadd_f32_x(h,a1,svld1_f32(h,src+16));""" if residual else ''
    activation='a0=svmax_f32_x(l,a0,z); a1=svmax_f32_x(h,a1,z);' if relu else ''
    return f'''for(long r=0;r<{'top' if t==0 else 'bottom'};r++){{
       auto a0=svadd_f32_x(l,bias0,svread_hor_za32_f32_m(z,l,{t},r));
       auto a1=svadd_f32_x(h,bias1,svread_hor_za32_f32_m(z,h,{t+1},r));
       {activation}
       {addition}
       auto dst={d}+(i+{8*t}+r)*N+j;
       svst1_f32(l,dst,a0);
       if(j+16<N) svst1_f32(h,dst+16,a1);
     }}'''
