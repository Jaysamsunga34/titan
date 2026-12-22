"""Offline export: fold inference BN before per-output-channel quantization."""
import struct
from pathlib import Path
import torch
from torch import nn

@torch.no_grad()
def export_cnn(model,x,path,int8=False):
    if type(model)!=nn.Sequential or any(m.training for m in model.modules()):
        raise ValueError('expected eval Sequential')
    if x.ndim not in (3,4) or x.dtype!=torch.float32 or x.device.type!='cpu':
        raise ValueError('expected CPU float32 NCL or NCHW')
    one=x.ndim==3
    C,B,M,A=(nn.Conv1d,nn.BatchNorm1d,nn.MaxPool1d,nn.AvgPool1d) if one else (nn.Conv2d,nn.BatchNorm2d,nn.MaxPool2d,nn.AvgPool2d)
    def pair(v,d=1):
        if isinstance(v,int):v=(v,)*(x.ndim-2)
        return (d,v[0]) if one else tuple(v)
    c=x.size(1)
    h,w=pair(x.shape[2:])
    original=(c,h,w)
    seq=list(model)
    blocks=[]
    while seq:
        m=seq.pop(0)
        relu=False
        if type(m)==C:
            if (m.groups!=1 or pair(m.dilation)!=(1,1) or isinstance(m.padding,str)
                or m.padding_mode!='zeros' or m.in_channels!=c):
                raise ValueError('unsupported convolution')
            if seq and type(seq[0])==B:
                bn=seq.pop(0)
                if not bn.track_running_stats:raise ValueError('BN needs running statistics')
                m=torch.nn.utils.fusion.fuse_conv_bn_eval(m,bn)
            if seq and type(seq[0])==nn.ReLU:
                relu=True
                seq.pop(0)
            kind=0
            n=m.out_channels
        elif type(m) in (M,A):
            if (m.ceil_mode or pair(m.padding,0)!=(0,0) or getattr(m,'return_indices',False)
                or pair(getattr(m,'dilation',1))!=(1,1) or getattr(m,'divisor_override',None)!=None):
                raise ValueError('unsupported pooling')
            kind=1 if type(m)==M else 2
            n=c
        else:raise ValueError(f'unsupported layer {m}')
        kh,kw=pair(m.kernel_size)
        sh,sw=pair(m.stride or m.kernel_size)
        ph,pw=pair(m.padding,0)
        h,w=(h+2*ph-kh)//sh+1,(w+2*pw-kw)//sw+1
        if min(h,w)<1 or max(*original,h,w,n,kh,kw,sh,sw,ph,pw)>16384:raise ValueError('geometry')
        data=[struct.pack('<10I',kind,n,kh,kw,sh,sw,ph,pw,relu,0)]
        if kind==0:
            weight=m.weight.flatten(1)
            bias=m.bias if m.bias is not None else torch.zeros(n)
            if any(t.dtype!=torch.float32 or t.device.type!='cpu' or not t.isfinite().all() for t in (weight,bias)):raise ValueError('invalid weights')
            k=weight.size(1)
            if k>16384:raise ValueError('reduction too large')
            stride=(n+31)//32*32
            if int8:
                scale=weight.abs().amax(1)/127
                scale[scale==0]=1
                data.append(scale.numpy().tobytes())
                packed=torch.zeros(stride,(k+3)//4*4,dtype=torch.int8)
                packed[:n,:k]=(weight/scale[:,None]).round().clamp(-127,127).to(torch.int8)
                packed=packed.view(stride,-1,4).transpose(0,1)
            else:
                packed=torch.zeros(k,stride)
                packed[:,:n]=weight.T
            data.extend([packed.numpy().tobytes(),bias.detach().numpy().tobytes()])
        blocks.append(b''.join(data))
        c=n
    if not 1<=len(blocks)<=64:raise ValueError('stage count')
    Path(path).write_bytes(struct.pack('<8s6I',b'TITAN003',len(blocks),int8,*original,0)+b''.join(blocks))
