"""Inference-only Titan for Apple M5. No build or tuning fallback."""
import ctypes
import hashlib
from functools import lru_cache
from pathlib import Path
import torch
from .ir import check,lower,optimize,reference
from .manifest import SHA256

ROOT=Path(__file__).parent
def digest(data):
    return hashlib.sha256(data).hexdigest()

def hardware():
    def query(key):
        data=ctypes.create_string_buffer(256)
        length=ctypes.c_size_t(len(data))
        if ctypes.CDLL(None).sysctlbyname(key,data,ctypes.byref(length),None,0):
            raise RuntimeError("Titan requires macOS on Apple M5")
        return data.raw[:length.value]
    return (query(b'machdep.cpu.brand_string').rstrip(bytes(1))==b'Apple M5'
            and int.from_bytes(query(b'hw.optional.arm.FEAT_SME'),'little')==1)

@lru_cache(None)
def library(root):
    if not hardware():
        raise RuntimeError("This package requires an Apple M5 with SME")
    native=root/'kernel.dylib'
    if digest(native.read_bytes())!=SHA256:
        raise RuntimeError("Titan kernel checksum mismatch")
    lib=ctypes.CDLL(str(native))
    lib.width.restype=ctypes.c_int
    if lib.width()!=16:
        raise RuntimeError("Titan requires 512-bit streaming vectors")
    run=lib.run
    run.argtypes=[ctypes.c_void_p]*4
    run.restype=None
    return run,root/'kernel.cpp',SHA256,True,0.,0.

def compile(model,example_inputs,target='cpu',opt_level=3,*,max_scratch=None):
    if target!='cpu' or opt_level!=3:
        raise ValueError('Packaged inference supports CPU O3 only')
    x,=example_inputs
    original,w=lower(model,x)
    graph,trace=optimize(original,w,{'dead','fold','fuse','reuse'})
    matched=match(graph)
    if not matched:
        raise ValueError('No packaged kernel for this graph or shape. Requires a biased Linear, two-layer ReLU MLP or input residual with batch and output widths >=32.')
    p=Shared(original,graph,w,trace,matched,max_scratch)
    if not torch.allclose(p(x),reference(original,w,x),rtol=1e-4,atol=1e-5):
        raise ValueError('Packaged kernel failed numerical validation')
    return p

from .shared import match,Shared
