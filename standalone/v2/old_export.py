"""Offline export only. Deployment uses just the executable and two data files."""
import struct
from pathlib import Path
import torch
from ir import lower,optimize
from reusable import match

def export(model,x,path):
    original,w=lower(model,x)
    graph,_=optimize(original,w,{'fold','dead','fuse','reuse'})
    matched=match(graph)
    if not matched:
        raise ValueError('Expected biased linear, ReLU MLP or residual MLP')
    layers,kind=matched
    k=x.shape[1]
    h=layers[0].shape[1]
    n=layers[-1].shape[1]
    if max(k,h,n)>16384: raise ValueError('Dimensions exceed native limits')
    with Path(path).open('wb') as f:
        f.write(struct.pack('<8s6I',b'TITAN001',kind,k,h,n,0,0))
        for layer in layers:
            weight,bias=[w[i] for i in layer.args[1:]]
            cols,inner=weight.shape
            packed=torch.zeros(inner,(cols+31)//32*32,dtype=torch.float32)
            packed[:,:cols].copy_(weight.T)
            packed.numpy().tofile(f)
            bias.numpy().tofile(f)
