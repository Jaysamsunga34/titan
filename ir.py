from collections import namedtuple
from collections import Counter
from math import prod
import operator
import torch
from torch import nn

Value=namedtuple('Value','id op args shape trans relu dtype',defaults=(False,False,'float32'))

def check(x, shape):
    if (not isinstance(x, torch.Tensor) or x.device.type != 'cpu'
        or x.dtype != torch.float32 or x.layout != torch.strided
        or not x.is_contiguous() or x.is_neg() or x.requires_grad
        or tuple(x.shape) != shape or len(shape) not in (1,2)
        or min(shape)<1 or prod(shape)>=2**31
        or x.untyped_storage().nbytes()<4*(x.storage_offset()+x.numel())):
        raise ValueError(f'Expected contiguous CPU float32 {shape} without gradients')

def verify(g):
    seen={}
    for v in g:
        if (v.id in seen or v.dtype!='float32' or len(v.shape) not in (1,2)
            or min(v.shape)<1 or prod(v.shape)>=2**31 or any(i not in seen for i in v.args)):
            raise ValueError(v)
        a=[seen[i] for i in v.args]
        if v.op=='mm':
            if len(a) not in (2,3) or any(len(s)!=2 for s in a[:2]):
                raise ValueError(v)
            k,n=a[1][::-1] if v.trans else a[1]
            valid=a[0][1]==k and v.shape==(a[0][0],n) and (len(a)==2 or a[2]==(n,))
        elif v.op=='add':
            valid=len(a)==2 and a[0]==v.shape and a[1] in (v.shape,v.shape[-1:])
        elif v.op in ('relu','output'):
            valid=a==[v.shape]
        else:
            valid=v.op in ('input','const') and not a
        if not valid or (v.op!='mm' and (v.trans or v.relu)):
            raise ValueError(v)
        seen[v.id]=v.shape
    if g[-1].op!='output' or len(g[-1].shape)!=2 or sum(v.op=='input' for v in g)!=1:
        raise ValueError('Expected one input and a matrix output')

def lower(model,x):
    if not isinstance(model,nn.Module) or not isinstance(x,torch.Tensor):
        raise ValueError('Expected a PyTorch module and tensor')
    if any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        raise ValueError('Forward hooks are unsupported. Remove them before compilation.')
    if any('forward' in vars(m) for m in model.modules()):
        raise ValueError('Instance-level forward overrides cannot be traced reliably')
    if any(m.training for m in model.modules()) or x.ndim!=2:
        raise ValueError('Expected eval and matrix')
    check(x,tuple(x.shape))
    g=[]; env={}; weights={}
    def emit(op,args,shape,trans=False):
        g.append(Value(len(g),op,tuple(args),tuple(shape),trans))
        return len(g)-1
    def const(t):
        t=t.detach().contiguous().clone()
        check(t,tuple(t.shape))
        i=emit('const',(),t.shape)
        weights[i]=t
        return i
    # Directly lower the exact standard containers. Custom modules still use FX.
    if (type(model) is nn.Sequential and len(model) and
        all(type(layer) in (nn.Linear,nn.ReLU) and not getattr(layer,'inplace',False)
            for layer in model)):
        i=emit('input',(),x.shape)
        for layer in model:
            if type(layer) is nn.Linear:
                args=[i,const(layer.weight)]
                if layer.bias is not None:
                    args.append(const(layer.bias))
                i=emit('mm',args,(x.shape[0],layer.weight.shape[0]),True)
            else:
                i=emit('relu',[i],g[i].shape)
        emit('output',[i],g[i].shape)
        verify(g)
        return g,weights
    fx=torch.fx.symbolic_trace(model)
    for node in fx.graph.nodes:
        try:
            if node.op=='placeholder':
                i=emit('input',(),x.shape)
            elif node.op=='get_attr':
                i=const(fx.get_parameter(node.target) if node.target in dict(fx.named_parameters()) else fx.get_buffer(node.target))
            else:
                op=fx.get_submodule(node.target) if node.op=='call_module' else node.target
                args=[env[t] for t in node.args if t is not None]
                s=g[args[0]].shape
                if node.kwargs and not (op is torch.nn.functional.linear and set(node.kwargs)=={'bias'}):
                    raise ValueError('unsupported keywords')
                if node.op=='output':
                    i=emit('output',args,s)
                elif type(op) is nn.Linear or op in (torch.nn.functional.linear,operator.matmul,torch.mm,torch.matmul,'mm','matmul'):
                    trans=type(op) is nn.Linear or op is torch.nn.functional.linear
                    if type(op) is nn.Linear:
                        args.append(const(op.weight))
                        if op.bias is not None:
                            args.append(const(op.bias))
                    elif node.kwargs.get('bias') is not None:
                        args.append(env[node.kwargs['bias']])
                    i=emit('mm',args,(s[0],g[args[1]].shape[0 if trans else 1]),trans)
                elif (type(op) is nn.ReLU and not op.inplace) or op in (torch.relu,'relu'):
                    i=emit('relu',args,s)
                elif op in (operator.add,torch.add,'add'):
                    i=emit('add',args,s)
                else:
                    raise ValueError('unsupported operation')
            env[node]=i
        except (KeyError,IndexError,TypeError,ValueError,AttributeError) as e:
            raise ValueError(f'{node.format_node()} unsupported operands or operation: {e}') from e
    verify(g)
    return g,weights

def evaluate(v,a):
    if v.op=='mm':
        y=a[0]@(a[1].T if v.trans else a[1])
        if len(a)==3:
            y=y+a[2]
        return y.relu() if v.relu else y
    if v.op=='add':
        return a[0]+a[1]
    return a[0].relu() if v.op=='relu' else a[0]

def reference(g,w,x):
    env=dict(w)
    for v in g:
        if v.op!='const':
            env[v.id]=x if v.op=='input' else evaluate(v,[env[i] for i in v.args])
    return env[g[-1].id]

def optimize(g,w,passes):
    trace=[]
    for name in ('fold','dead','fuse'):
        if name not in passes:
            continue
        old=g
        if name=='fold':
            g=[]
            for v in old:
                if v.op in ('add','relu') and prod(v.shape)<=65536 and all(i in w for i in v.args):
                    w[v.id]=evaluate(v,[w[i] for i in v.args])
                    v=Value(v.id,'const',(),v.shape)
                g.append(v)
        if name=='dead':
            live={old[-1].id}
            for v in reversed(old):
                if v.id in live:
                    live.update(v.args)
            g=[v for v in old if v.id in live or v.op=='input']
        if name=='fuse':
            uses=Counter(i for v in old for i in v.args)
            built={}
            for v in old:
                if v.op in ('relu','add'):
                    p=built[v.args[0]]
                    if (p.op=='mm' and uses[p.id]==1 and not p.relu and
                        (v.op=='relu' or (len(p.args)==2 and len(built[v.args[1]].shape)==1))):
                        del built[p.id]
                        v=p._replace(id=v.id,args=p.args+v.args[1:],relu=v.op=='relu')
                    else:
                        trace.append(f'skip v{v.id}: requires single-use mm and compatible epilogue')
                built[v.id]=v
            g=list(built.values())
        verify(g)
        trace.append(f'{name}: '+('unchanged' if old==g else f'{len(old)} → {len(g)} nodes'))
    return g,trace

def plan(g,reuse):
    last={i:t for t,v in enumerate(g) for i in v.args}
    slots=[]; layout={}
    for t,v in enumerate(g):
        if v.op in ('const','input','output'):
            continue
        size=(prod(v.shape)+15)//16*16
        start=0
        for offset,length,end in sorted(slots):
            if reuse and end<t:
                continue
            if start+size<=offset:
                break
            start=max(start,offset+length)
        end=last.get(v.id,t)
        for o,l,e in slots:
            if e>=t and start<o+l and o<start+size:
                raise ValueError('live buffers overlap')
        slots.append((start,size,end))
        layout[v.id]=(start,size,t,end)
    return layout,max((o+l for o,l,e in slots),default=0)
