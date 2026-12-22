import sme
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
    def build(tile,pack,rows=1):
        if rows==32 and (tile!=32 or not sme.available()):
            raise ValueError("SME requires 512-bit streaming vectors")
        if type(rows)!=int or rows not in (1,2,4,8,32) or (rows>1 and (not pack or tile not in (8,16,24,32))):
            raise ValueError('invalid register block')
        if type(tile)!=int or not 0<=tile<=128 or type(pack)!=bool:
            raise ValueError('invalid schedule')
        return Program(original,g,w,trace,'reuse' in passes,tile,pack,max_scratch,rows)
    if opt_level==3 and schedule is None:
        from tuning import select
        return select(build,x,reference(original,w,x),g,max_scratch)
    default=(16,True) if opt_level>=2 else (0,False)
    if opt_level==2 and x.shape[0]>=16 and any(v.trans and v.shape[1]>=16 for v in g):
        default=(16,True,4)
    return build(*(schedule or default))
