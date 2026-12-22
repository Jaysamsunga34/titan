"""Strict Metal backend for static dense Titan graphs."""
import ctypes as c,subprocess,weakref,threading,tempfile,os
from math import prod
from pathlib import Path
import torch,backend
from ir import plan,check,reference

def bridge():
    src=Path(__file__).with_name('metal')/'bridge.mm'
    path=backend.ROOT/(backend.digest(src.read_bytes())+'.dylib')
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=backend.ROOT) as tmp:
            dst=Path(tmp)/'bridge.dylib'
            subprocess.run(['clang++','-dynamiclib','-fobjc-arc','-O2','-std=c++17','-framework','Metal','-framework','Foundation',str(src),'-o',str(dst)],check=True)
            os.replace(dst,path)
    lib=c.CDLL(str(path))
    ptr=c.c_void_p
    lib.create.argtypes=[c.c_char_p,c.c_int,ptr]+[c.c_long]*4
    lib.create.restype=ptr
    lib.execute.argtypes=[ptr]*4
    lib.execute.restype=c.c_double
    lib.release_context.argtypes=[ptr]
    lib.release_context.restype=None
    return lib

def generate(g,w,layout):
    src=['#include <metal_stdlib>','using namespace metal;']
    data=[];offset=0;loc={};sizes=[]
    shape={v.id:v.shape for v in g}
    for v in g:
        if v.op=='input':loc[v.id]='x';continue
        if v.op=='const':
            loc[v.id]=f'(weights+{offset})'
            data.append(w[v.id].flatten());offset+=prod(v.shape)
            continue
        a=[loc[i] for i in v.args]
        if len(v.shape)!=2:raise ValueError('Metal requires matrix operations')
        m,n=v.shape
        d='out' if v.op=='output' else f'(scratch+{layout[v.id][0]})'
        loc[v.id]=d
        name=f'stage{len(sizes)//2}'
        sizes.extend([n,m])
        src.append(f'''kernel void {name}(device const float* x [[buffer(0)]],device const float* weights [[buffer(1)]],
 device float* scratch [[buffer(2)]],device float* out [[buffer(3)]],
 uint2 gid [[thread_position_in_grid]],uint2 localid [[thread_position_in_threadgroup]]){{
 uint row=gid.y,col=gid.x,idx=row*{n}+col;
 bool valid=row<{m} && col<{n};''')
        if v.op=='mm':
            k=shape[v.args[0]][1]
            bindex=f'col*{k}+bk' if v.trans else f'bk*{n}+col'
            bias=f'+{a[2]}[col]' if len(a)==3 else ''
            src.append(f'''threadgroup float A[16][16],B[16][16];
 float acc=0;
 for(uint base=0;base<{k};base+=16){{
  uint ak=base+localid.x,bk=base+localid.y;
  A[localid.y][localid.x]=(row<{m} && ak<{k})?{a[0]}[row*{k}+ak]:0.0f;
  B[localid.y][localid.x]=(col<{n} && bk<{k})?{a[1]}[{bindex}]:0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint p=0;p<16;p++)acc+=A[localid.y][p]*B[p][localid.x];
  threadgroup_barrier(mem_flags::mem_threadgroup);
 }}
 if(valid){{float z=acc{bias}; {d}[idx]={'max(z,0.0f)' if v.relu else 'z'};}}''')
        else:
            expr=f'{a[0]}[idx]'
            if v.op=='relu': expr=f'max({expr},0.0f)'
            elif v.op=='add':expr+=f'+{a[1]}[idx%{prod(shape[v.args[1]])}]'
            elif v.op!='output':raise ValueError(v.op)
            src.append(f'if(valid) {d}[idx]={expr};')
        src.append('}')
    return '\n'.join(src),sizes,torch.cat(data) if data else torch.zeros(1)

class Metal:
    def __init__(self,g,w,x,limit):
        self.shape=tuple(x.shape);self.dims=g[-1].shape
        self.layout,slots=plan(g,True)
        self.bytes=4*slots
        if limit is not None and self.bytes>limit:raise ValueError('Metal scratch budget exceeded')
        src,sizes,constants=generate(g,w,self.layout)
        self.source=backend.ROOT/(backend.digest(src.encode())+'.metal')
        backend.atomic(self.source,src.encode())
        self.lib=bridge()
        if not self.lib.devices():raise RuntimeError('Metal unavailable: zero visible devices')
        self.ctx=self.lib.create(src.encode(),len(sizes)//2,constants.data_ptr(),constants.numel()*4,x.numel()*4,max(4,self.bytes),prod(self.dims)*4)
        if not self.ctx:raise RuntimeError('Metal pipeline creation failed')
        weakref.finalize(self,self.lib.release_context,self.ctx)
        self.sizes=(c.c_uint*len(sizes))(*sizes)
        self.lock=threading.Lock()
        torch.testing.assert_close(self(x),reference(g,w,x),rtol=1e-4,atol=1e-5)
    def __call__(self,x):
        check(x,self.shape)
        y=torch.empty(self.dims,device='cpu',dtype=torch.float32)
        with self.lock:
            self.gpu_us=self.lib.execute(self.ctx,x.data_ptr(),y.data_ptr(),self.sizes)
            if self.gpu_us<0:raise RuntimeError('Metal dispatch failed')
        return y
    def explain(self):
        return f'Metal 16x16, {self.bytes} scratch bytes, {self.source}'

def dense_bridge():
    src=Path(__file__).parent/'metal/dense.mm'
    libpath=backend.ROOT/(backend.digest(src.read_bytes())+'.dylib')
    if not libpath.exists():
        with tempfile.TemporaryDirectory(dir=backend.ROOT) as folder:
            dest=Path(folder)/'dense.dylib'
            subprocess.run(['clang++','-std=c++17','-O3','-dynamiclib','-fobjc-arc',str(src),'-framework','Metal','-framework','Foundation','-framework','MetalPerformanceShaders','-o',str(dest)],check=True)
            os.replace(dest,libpath)
    lib=c.CDLL(str(libpath))
    lib.prepare.argtypes=[c.c_uint]*3+[c.c_void_p]*4
    lib.prepare.restype=c.c_void_p
    lib.destroy.argtypes=[c.c_void_p]
    lib.destroy.restype=None
    lib.dispatch_dense.argtypes=[c.c_void_p]*3
    lib.dispatch_dense.restype=c.c_double
    return lib

def dense_weights(g,w):
    nodes=[v for v in g if v.op!='const']
    if [v.op for v in nodes] not in (['input','mm','output'],['input','mm','mm','add','output']):
        raise ValueError('Expected Linear-ReLU or a two-layer residual graph')
    x,first=nodes[:2]
    if not first.relu or nodes[-1].args!=(nodes[-2].id,):
        raise ValueError('Expected ReLU after first dense layer')
    params=[]
    previous=x
    for mm in nodes[1:3] if len(nodes)==5 else [first]:
        if not mm.trans or len(mm.args)!=3 or mm.args[0]!=previous.id or any(i not in w for i in mm.args[1:]):
            raise ValueError('Expected biased dense layer with fixed weights')
        params.extend(w[i].contiguous() for i in mm.args[1:])
        previous=mm
    if len(nodes)==5:
        if previous.relu or previous.shape!=x.shape or set(nodes[3].args)!={previous.id,x.id}:
            raise ValueError('Expected final input residual')
    return params

class DenseMetal:
    def __init__(self,g,w,x,limit):
        params=dense_weights(g,w)
        self.shape=tuple(x.shape)
        self.dims=g[-1].shape
        self.bytes=4*x.shape[0]*params[0].shape[0] if len(params)==4 else 0
        if limit is not None and self.bytes>limit:raise ValueError('Metal scratch budget exceeded')
        self.lib=dense_bridge()
        self.ctx=self.lib.prepare(*self.shape,params[0].shape[0],*[p.data_ptr() for p in params],*([None]* (4-len(params))))
        if not self.ctx:raise RuntimeError('Metal dense pipeline unavailable')
        weakref.finalize(self,self.lib.destroy,self.ctx)
        self.lock=threading.Lock()
        torch.testing.assert_close(self(x),reference(g,w,x),rtol=1e-4,atol=1e-5)
    def __call__(self,x):
        check(x,self.shape)
        y=torch.empty(self.dims,dtype=torch.float32,device='cpu')
        with self.lock:
            self.gpu_us=self.lib.dispatch_dense(self.ctx,x.data_ptr(),y.data_ptr())
            if self.gpu_us<0:raise RuntimeError('Dense dispatch failed')
        return y
    def explain(self):
        return f'MPSMatrixMultiplication and fused Metal postprocessing, {self.bytes} scratch bytes'
