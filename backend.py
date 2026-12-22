import ctypes, hashlib, json, os, platform, shlex, subprocess, tempfile, time
from pathlib import Path
from math import prod
import torch
from ir import check,plan

ROOT=Path(__file__).resolve().parent/'build'
ROOT.mkdir(exist_ok=True)
FLAGS=['clang++','-std=c++17','-O2','-ffp-contract=off','-shared','-fPIC']
def hardware():
    if platform.system()=='Darwin':
        def query(name):
            data=ctypes.create_string_buffer(256)
            size=ctypes.c_size_t(len(data))
            if ctypes.CDLL(None).sysctlbyname(name,data,ctypes.byref(size),None,0):
                raise OSError(name)
            return data.raw[:size.value]
        try:
            model=query(b'hw.model').rstrip(bytes(1)).decode()
            chip=query(b'machdep.cpu.brand_string').rstrip(bytes(1)).decode()
            gb=int.from_bytes(query(b'hw.memsize'),'little')//2**30
            return [f'Model Identifier: {model}',f'Chip: {chip}',f'Memory: {gb} GB']
        except OSError:
            return [platform.machine(),platform.processor()]
    return next((s for s in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in s),platform.processor())

from functools import lru_cache

@lru_cache(None)
def environment():
    return [hardware(),platform.platform(),platform.machine(),platform.processor(),subprocess.check_output(['clang++','--version'],text=True),FLAGS]

def __getattr__(name):
    if name!='ENV':
        raise AttributeError(name)
    return environment()
def digest(b):
    return hashlib.sha256(b).hexdigest()

def atomic(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
    os.replace(f.name,path)

from microkernel import blocked
import sme

def emit(g,w,layout,tile,pack,rows=1):
    code=['extern "C" void run(const float*x,const float*const*c,float*out,float*s){']
    panel = rows==6 or (rows==8 and tile==12)
    direct=None
    skip=None
    residual=None
    if rows==32:
        code[0]='#include <arm_sme.h>\nextern "C" __arm_locally_streaming __arm_new("za") void run(const float*x,const float*const*c,float*out,float*s){'
        end=max((o+l for o,l,_,_ in layout.values()),default=0)
        code.append(f'auto panel=s+{end};')
    if rows==32 or panel:
        if g[-1].args[0] in layout:
            direct=g[-1].args[0]
        # A terminal x + Linear uses the original input, whose lifetime
        # spans the whole call. Never fuse a shared product or broadcast.
        if len(g)>=4:
            last,add=g[-3:-1]
            inp=next(node for node in g if node.op=='input')
            if (not panel and add.op=='add' and direct==add.id and last.op=='mm' and last.trans
                and pack and last.args[1] in w and inp.shape==last.shape
                and add.args in ((inp.id,last.id),(last.id,inp.id))):
                skip=add.id
                direct=last.id
                residual='x'
    dims={v.id:v.shape for v in g}
    constants=[]; packed={}
    for v in g:
        if v.id==skip: continue
        d=f'v{v.id}'
        args=[f'v{i}' for i in v.args]
        size=prod(v.shape)
        if v.op=='input':
            code.append(f'auto {d}=x;')
        elif v.op=='const':
            code.append(f'auto {d}=c[{len(constants)}];')
            constants.append(w[v.id])
        elif v.op=='output':
            if direct is not None: continue
            code.append(f'for(long i=0;i<{size};++i) out[i]={args[0]}[i];')
        else:
            code.append(f'auto {d}=out;' if v.id==direct else f'auto {d}=s+{layout[v.id][0]};')
            a=args[0]
            if v.op=='relu':
                code.append(f'for(long i=0;i<{size};++i) {d}[i]={a}[i]<0?0:{a}[i];')
            elif v.op=='add':
                code.append(f'for(long i=0;i<{size};++i) {d}[i]={a}[i]+{args[1]}[i%{prod(dims[v.args[1]])}];')
            elif v.op=='mm':
                m,n=v.shape
                k=dims[v.args[0]][1]
                b=args[1]; trans=v.trans
                if pack and trans and v.args[1] in w:
                    if b not in packed:
                        packed[b]=f'c[{len(constants)}]'
                        weight=w[v.args[1]].T
                        if rows>1:
                            alignment=tile if panel else (32 if rows==32 else 4)
                            stride=(n+alignment-1)//alignment*alignment
                            buf=weight.new_zeros((k,stride))
                            buf[:,:n].copy_(weight)
                            if panel:
                                buf=buf.view(k,-1,tile).transpose(0,1).contiguous()
                            constants.append(buf)
                        else:
                            constants.append(weight.contiguous())
                    b=packed[b]; trans=False
                ix=f'j*{k}+p' if trans else f'p*{n}+j'
                mul=f'{a}[i*{k}+p]*{b}[{ix}]'
                bias=f'+{args[2]}[j]' if len(args)==3 else ''
                if rows>1 and pack and v.trans and v.args[1] in w:
                    if rows==32:
                        code.append(sme.kernel(a,b,d,args[2] if len(args)==3 else None,v.relu,m,k,n,residual if v.id==direct else None))
                        continue
                    code.append(blocked(a,b,d,bias,v.relu,m,k,n,tile,rows,(n+3)//4*4,panel))
                    continue
                store=f'{d}[i*{n}+j]='+('z<0?0:z;' if v.relu else 'z;')
                code.append(f'for(long i=0;i<{m};++i){{')
                if not tile:
                    code.append(f'''for(long j=0;j<{n};++j){{
 float sum=0;
 for(long p=0;p<{k};++p) sum+={mul};
 float z=sum{bias}; {store}
}}''')
                else:
                    code.append(f'''for(long lo=0;lo<{n};lo+={tile}){{
 float acc[{tile}]={{}};
 long hi=lo+{tile}<{n}?lo+{tile}:{n};
 for(long p=0;p<{k};++p)
   for(long j=lo;j<hi;++j) acc[j-lo]+={mul};
 for(long j=lo;j<hi;++j){{float z=acc[j-lo]{bias}; {store}}}
}}''')
                code.append('}')
    return '\n'.join(code+['}']),constants

class Program:
    def __init__(self,original,g,w,trace,reuse,tile,pack,limit,rows=1):
        self.original,self.graph,self.trace=original,g,trace
        self.shape=next(v.shape for v in g if v.op=='input')
        self.dims=g[-1].shape
        self.layout,self.scratch=plan(g,reuse)
        if rows==32:
            dims={v.id:v.shape for v in g}
            self.scratch+=32*max((dims[v.args[0]][1] for v in g if v.op=='mm'),default=0)
        self.bytes=self.scratch*4
        if limit is not None and self.bytes>limit:
            raise ValueError(f'scratch requires {self.bytes} bytes, budget {limit}')
        t=time.perf_counter()
        src,self._constants=emit(g,w,self.layout,tile,pack,rows)
        self.emit_pack_ms=(time.perf_counter()-t)*1000
        self.schedule=(tile,pack) if rows==1 else (tile,pack,rows)
        self.key=digest(repr((environment(),src,g,self.schedule,2)).encode())
        folder=ROOT/self.key
        folder.mkdir(exist_ok=True)
        self.source=folder/'kernel.cpp'
        lib=folder/'kernel.so'
        checksum=folder/'sha256'
        self.hit=lib.exists() and checksum.exists() and digest(lib.read_bytes())==checksum.read_text()
        atomic(self.source,src.encode())
        atomic(folder/'graph.txt',self.explain().encode())
        t=time.perf_counter()
        if not self.hit:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                dest=Path(tmp)/'kernel.so'
                cmd=FLAGS+(['-mcpu=native'] if rows==32 else [])+[str(self.source),'-o',str(dest)]
                atomic(folder/'command.txt',shlex.join(cmd).encode())
                subprocess.run(cmd,check=True)
                sha=digest(dest.read_bytes())
                os.replace(dest,lib)
                atomic(checksum,sha.encode())
        self.compile_ms=(time.perf_counter()-t)*1000
        t=time.perf_counter()
        self._run=ctypes.CDLL(str(lib)).run
        self._run.argtypes=[ctypes.c_void_p]*4
        self._run.restype=None
        self.load_ms=(time.perf_counter()-t)*1000
        self._ptrs=(ctypes.c_void_p*len(self._constants))(*(w.data_ptr() for w in self._constants))

    def explain(self):
        return '\n'.join(map(str,[*self.graph,*self.trace,self.layout,self.schedule,f'{self.bytes} scratch bytes',self.source]))

    def bind(self,x):
        check(x,self.shape)
        out=torch.empty(self.dims,device='cpu',dtype=torch.float32)
        tmp=torch.empty(self.scratch,device='cpu',dtype=torch.float32)
        args=x.data_ptr(),self._ptrs,out.data_ptr(),tmp.data_ptr()
        def invoke(owners=(x,tmp,out)):
            self._run(*args)
            return out
        return invoke

    def __call__(self,x):
        return self.bind(x)()
