"""Offline export of trusted eval models. Activations remain FP32."""
import struct
from pathlib import Path
import torch
from torch import nn
from ir import lower,optimize
from reusable import match

def export(model,x,path,*,quantize=False):
    if any(m.training for m in model.modules()) or x.dtype!=torch.float32 or x.device.type!='cpu':
        raise ValueError('expected eval, CPU float32')
    seq=list(model) if type(model)==nn.Sequential else [model]
    geometry=[0]*9
    relu=False
    if seq and type(seq[0]) in (nn.Conv1d,nn.Conv2d):
        layer=seq[0]
        one=type(layer)==nn.Conv1d
        if (len(seq)>2 or (len(seq)==2 and type(seq[1])!=nn.ReLU)
            or layer.groups!=1 or any(v!=1 for v in layer.dilation)
            or layer.padding_mode!='zeros' or isinstance(layer.padding,str)
            or x.ndim!=(3 if one else 4) or x.shape[1]!=layer.in_channels):
            raise ValueError('unsupported convolution')
        relu=len(seq)==2
        hw=[1,x.shape[-1]] if one else list(x.shape[-2:])
        pair=lambda v,default: [default,v[0]] if one else list(v)
        geometry=[layer.in_channels,*hw,*pair(layer.kernel_size,1),*pair(layer.stride,1),*pair(layer.padding,0)]
        kind=3
        weight=layer.weight.detach().flatten(1)
        h,k=weight.shape
        n=h
        layers=[(weight,layer.bias)]
    else:
        original,w=lower(model,x)
        graph,_=optimize(original,w,{'fold','dead','fuse','reuse'})
        matched=match(graph)
        if not matched: raise ValueError('unsupported dense model')
        nodes,kind=matched
        k,h,n=x.shape[1],nodes[0].shape[1],nodes[-1].shape[1]
        layers=[(w[v.args[1]],w[v.args[2]]) for v in nodes]
    if max(k,h,n,*geometry)>16384: raise ValueError('dimensions exceed native limits')
    content=[struct.pack('<8s16I',b'TITAN002',kind,k,h,n,int(quantize),int(relu),*geometry,0)]
    for weight,bias in layers:
        cols,inner=weight.shape
        if bias is None: bias=torch.zeros(cols)
        if any(t.dtype!=torch.float32 or t.device.type!='cpu' or not t.isfinite().all() for t in (weight,bias)):
            raise ValueError('expected finite CPU float32 parameters')
        if quantize:
            scale=weight.abs().amax(1)/127
            scale[scale==0]=1
            weight=(weight/scale[:,None]).round().clamp(-127,127).to(torch.int8)
            content.append(scale.numpy().tobytes())
        packed=weight.new_zeros(inner,(cols+31)//32*32)
        packed[:,:cols].copy_(weight.T)
        content.extend([packed.numpy().tobytes(),bias.detach().numpy().tobytes()])
    Path(path).write_bytes(b''.join(content))
