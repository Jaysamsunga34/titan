"""Offline export: fold inference BN before per-output-channel quantization."""
import struct
from pathlib import Path
import torch
from torch import nn

class ResidualBlock(nn.Module):
    """Two stride-one convolutions with identity skip and post-add ReLU."""
    def __init__(self,channels,dim=2,kernel=3):
        super().__init__()
        C,B=(nn.Conv2d,nn.BatchNorm2d) if dim==2 else (nn.Conv1d,nn.BatchNorm1d)
        self.body=nn.Sequential(C(channels,channels,kernel,padding=kernel//2,bias=False),
            B(channels),nn.ReLU(),C(channels,channels,kernel,padding=kernel//2,bias=False),B(channels))
    def forward(self,x):
        return torch.relu(self.body(x)+x)

def activation_scale(t):
    peak=float(t.abs().max())
    if not torch.isfinite(t).all():raise ValueError('nonfinite calibration')
    return max(peak/127,1e-12)

@torch.no_grad()
def export_cnn(model,x,path,int8=False,*,calibration=None,scale_factor=1.0):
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
    fixed=calibration is not None
    if fixed and (not int8 or calibration.shape[1:]!=x.shape[1:] or calibration.dtype!=torch.float32):
        raise ValueError('calibration requires int8 and matching input')
    sample=calibration if fixed else x[:1]
    if not 0.01<=scale_factor<=100:raise ValueError("invalid scale factor")
    initial=activation_scale(sample)*scale_factor if fixed else 0
    seq=[]
    flags={}
    version=fixed
    for child in model:
        if type(child)==ResidualBlock:
            version=True
            flags[len(seq)]=1
            flags[len(seq)+3]=2
            seq.extend(list(child.body))
            seq.append(nn.ReLU())
        else:seq.append(child)
    total=len(seq)
    skip=None
    blocks=[]
    while seq:
        flag=flags.get(total-len(seq),0)
        m=seq.pop(0)
        if type(m) in (nn.AdaptiveAvgPool1d,nn.AdaptiveAvgPool2d):
            if m.output_size not in (1,(1,),(1,1)):raise ValueError('global average only')
            m=A(w if one else (h,w))
        if type(m)==nn.Flatten:
            if h*w!=1 or len(seq)!=1 or type(seq[0])!=nn.Linear or m.start_dim!=1 or m.end_dim!=-1:
                raise ValueError('expected global pool / flatten / linear')
            fc=seq.pop()
            m=C(c,fc.out_features,1,bias=fc.bias is not None).eval()
            m.weight.copy_(fc.weight.reshape_as(m.weight))
            if fc.bias is not None:m.bias.copy_(fc.bias)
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
        if flag==1:skip=sample
        sample=m(sample)
        if flag==2:sample=sample+skip
        if relu:sample=sample.relu()
        data=[struct.pack('<f',activation_scale(sample)*scale_factor)] if fixed else []
        data.append(struct.pack('<10I',kind,n,kh,kw,sh,sw,ph,pw,relu,flag))
        if kind==0:
            weight=m.weight.flatten(1)
            bias=m.bias if m.bias is not None else torch.zeros(n)
            if any(t.dtype!=torch.float32 or t.device.type!='cpu' or not t.isfinite().all() for t in (weight,bias)):raise ValueError('invalid weights')
            if fixed:
                channels=(c+3)//4*4
                padded=weight.new_zeros(n,channels,kh*kw)
                padded[:,:c]=weight.reshape(n,c,-1)
                weight=padded.reshape(n,-1,4,kh*kw).transpose(2,3).reshape(n,-1)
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
    if fixed and kind:raise ValueError('static graph must end on convolution or classifier')
    header=struct.pack('<8s5If',b'TITAN004' if version else b'TITAN003',len(blocks),2 if fixed else int8,*original,initial)
    Path(path).write_bytes(header+b''.join(blocks))
