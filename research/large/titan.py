import time
from ir import lower,optimize,reference
from backend import Program

PASSES={'dead','fold','fuse','reuse'}

def compile(model,example_inputs,target='cpu',opt_level=0,*,disable=(),schedule=None,max_scratch=None):
    if target!='cpu' or opt_level not in range(4):
        raise ValueError('CPU O0–O3 only')
    x,=example_inputs
    original,w=lower(model,x)
    passes=PASSES.difference(disable) if opt_level else set()
    g,trace=optimize(original,w,passes)
    def build(tile,pack):
        if type(tile)!=int or not 0<=tile<=128 or type(pack)!=bool:
            raise ValueError('invalid schedule')
        return Program(original,g,w,trace,'reuse' in passes,tile,pack,max_scratch)
    if opt_level==3 and schedule is None:
        from tuning import select
        return select(build,x,reference(original,w,x),g)
    return build(*(schedule or ((16,True) if opt_level>=2 else (0,False))))
