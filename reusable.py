"""One compiled SME library for dimension-polymorphic linear chains."""
import ctypes,os,shlex,subprocess,tempfile,time
from functools import lru_cache
import backend as be
import sme

def source():
    def mm(a,b,d,bias,relu,k,n,residual=None):
        return sme.kernel(a,b,d,bias,relu,'batch',k,n,residual)
    return '''#include <arm_sme.h>
extern "C" __arm_locally_streaming __arm_new("za")
void run(const float*x,const void*const*c,float*out,float*s){
 const long *meta=(const long*)c[0];
 const long batch=meta[0], input=meta[1], hidden=meta[2], output=meta[3], kind=meta[4];
 const float *w=(const float*)c[1], *b=(const float*)c[2];
 float *panel=s+meta[5];
 if(kind==0){
 const long cols=hidden;
''' + mm('x','w','out','b',False,'input','cols') + '''
 } else {
 {const long cols=hidden;
''' + mm('x','w','s','b',True,'input','cols') + '''
 }
 const long cols=output;
 const float *w2=(const float*)c[3], *b2=(const float*)c[4];
 if(kind==1){
''' + mm('s','w2','out','b2',False,'hidden','cols') + '''
 }else{
''' + mm('s','w2','out','b2',False,'hidden','cols','x') + '''
 }
 }
}'''

@lru_cache(maxsize=4)
def library(root):
    src=source().encode()
    key=be.digest(src+repr(be.ENV).encode())
    folder=root/('shared-'+key)
    folder.mkdir(exist_ok=True)
    cpp=folder/'kernel.cpp'
    lib=folder/'kernel.so'
    checksum=folder/'sha256'
    hit=lib.exists() and checksum.exists() and be.digest(lib.read_bytes())==checksum.read_text()
    start=time.perf_counter()
    if not hit:
        be.atomic(cpp,src)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            obj=be.Path(tmp)/'kernel.so'
            cmd=be.FLAGS+['-mcpu=native',str(cpp),'-o',str(obj)]
            be.atomic(folder/'command.txt',shlex.join(cmd).encode())
            subprocess.run(cmd,check=True)
            sha=be.digest(obj.read_bytes())
            os.replace(obj,lib)
            be.atomic(checksum,sha.encode())
    built=time.perf_counter()
    run=ctypes.CDLL(str(lib)).run
    run.argtypes=[ctypes.c_void_p]*4
    run.restype=None
    return run,cpp,key,hit,(built-start)*1000,(time.perf_counter()-built)*1000

def match(g):
    ops=[v for v in g if v.op!='const']
    kinds=[v.op for v in ops]
    if kinds not in (['input','mm','output'],['input','mm','mm','output'],
                     ['input','mm','mm','add','output']):
        return None
    x=ops[0]
    if g[0].op!='input':
        return None
    const={v.id for v in g if v.op=='const'}
    layers=[v for v in ops if v.op=='mm']
    prev=x.id
    for i,v in enumerate(layers):
        if (not v.trans or len(v.args)!=3 or v.args[0]!=prev or
            not set(v.args[1:])<=const or v.relu!=(i==0 and len(layers)==2)):
            return None
        prev=v.id
    if kinds[-2]=='add':
        if ops[-2].args not in ((prev,x.id),(x.id,prev)) or x.shape!=layers[-1].shape:
            return None
        prev=ops[-2].id
    if ops[-1].args!=(prev,) or x.shape[0]<32 or min(v.shape[1] for v in layers)<32:
        return None
    return layers,len(ops)-3

class Shared(be.Program):
    def __init__(self,original,g,w,trace,matched,limit):
        layers,kind=matched
        self.original,self.graph=original,g
        self.trace=trace+['reusable SME, validated without schedule search']
        self.shape=g[0].shape
        m,k=self.shape
        self.dims=g[-1].shape
        h=layers[0].shape[1]
        offset=((m*h+15)//16)*16 if kind else 0
        self.layout={layers[0].id:(0,offset,g.index(layers[0]),g.index(layers[-1]))} if kind else {}
        self.scratch=offset+32*max(k,h if kind else 0)
        self.bytes=4*self.scratch
        if limit is not None and self.bytes>limit:
            raise ValueError(f'scratch requires {self.bytes} bytes, budget {limit}')
        self.schedule=(32,True,32)
        t=time.perf_counter()
        self._meta=(ctypes.c_long*6)(m,k,h,self.dims[1],kind,offset)
        self._constants=[]
        for layer in layers:
            weight,bias=[w[i] for i in layer.args[1:]]
            n,inner=weight.shape
            packed=weight.new_zeros((inner,(n+31)//32*32))
            packed[:,:n].copy_(weight.T)
            self._constants.extend((packed,bias))
        self._ptrs=(ctypes.c_void_p*5)(ctypes.addressof(self._meta),*(v.data_ptr() for v in self._constants))
        self.emit_pack_ms=(time.perf_counter()-t)*1000
        before=library.cache_info().hits
        self._run,self.source,key,self.hit,self.compile_ms,self.load_ms=library(be.ROOT)
        if library.cache_info().hits>before:
            self.hit=True
            self.compile_ms=self.load_ms=0.
        self.key=be.digest(repr((key,g)).encode())
        self.search_ms=0.

def prepare():
    if sme.available():
        print('Reusable SME library:',library(be.ROOT)[1])

if __name__=='__main__':
    prepare()
