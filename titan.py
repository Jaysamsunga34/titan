import sme,torch,reusable
from ir import lower,optimize,reference
from backend import Program

PASSES={'dead','fold','fuse','reuse'}

def compile(model,example_inputs,target='cpu',opt_level=0,*,disable=(),schedule=None,max_scratch=None,retune=False):
    if target not in ('cpu','metal','metal_dense','metal_tiled') or type(opt_level) is not int or opt_level not in range(4):
        raise ValueError('Expected CPU O0–O3 or Metal O0–O2')
    disable=tuple(disable)
    if set(disable)-PASSES:
        raise ValueError(f'Unknown disabled passes: {set(disable)-PASSES}')
    if max_scratch is not None and (type(max_scratch) is not int or max_scratch<0):
        raise ValueError('max_scratch must be a nonnegative byte count')
    if schedule is not None and (not isinstance(schedule,(tuple,list)) or len(schedule) not in (2,3)):
        raise ValueError('Expected (tile, pack) or (tile, pack, rows)')
    x,=example_inputs
    original,w=lower(model,x)
    passes=PASSES.difference(disable) if opt_level else set()
    g,trace=optimize(original,w,passes)
    if target=='metal_dense':
        if schedule is not None or opt_level!=2: raise ValueError('metal_dense requires O2')
        from metal_backend import DenseMetal
        return DenseMetal(g,w,x,max_scratch)
    if target in ('metal','metal_tiled'):
        if schedule is not None or opt_level==3:
            raise ValueError('Metal supports O0–O2 with fixed tiles')
        from metal_backend import Metal,DenseMetal,dense_weights
        if target=='metal' and opt_level==2 and x.shape[0]>=448 and x.shape[1]>=384:
            try:
                params=dense_weights(g,w)
            except ValueError:
                pass  # General static graph. Use generated tiled shaders.
            else:
                if params[0].shape[0]>=384:
                    return DenseMetal(g,w,x,max_scratch)
        return Metal(g,w,x,max_scratch)
    def build(tile,pack,rows=1):
        if type(rows) is not int or type(tile) is not int or type(pack) is not bool:
            raise ValueError('Expected integer tile and rows, boolean pack')
        if rows==32 and (tile!=32 or not sme.available()):
            raise ValueError("SME requires 512-bit streaming vectors")
        if (type(rows)==int and type(tile)==int and rows in (6,8) and pack is True and tile in ((8,16) if rows==6 else (12,))):
            return Program(original,g,w,trace,'reuse' in passes,tile,pack,max_scratch,rows)
        if type(rows)!=int or rows not in (1,2,4,8,32) or (rows>1 and (not pack or tile not in (8,16,24,32))):
            raise ValueError('invalid register block')
        if type(tile)!=int or not 0<=tile<=128 or type(pack)!=bool:
            raise ValueError('invalid schedule')
        return Program(original,g,w,trace,'reuse' in passes,tile,pack,max_scratch,rows)
    if opt_level==3 and schedule is None:
        matched=reusable.match(g) if not retune else None
        if matched and sme.available():
            try:
                candidate=reusable.Shared(original,g,w,trace,matched,max_scratch)
            except ValueError as exc:
                if 'scratch requires' not in str(exc):
                    raise
            else:
                if torch.allclose(candidate(x),reference(original,w,x),rtol=1e-4,atol=1e-5):
                    return candidate
        from tuning import select
        return select(build,x,reference(original,w,x),g,max_scratch)
    default=(16,True) if opt_level>=2 else (0,False)
    if opt_level==2 and x.shape[0]>=16 and any(v.trans and v.shape[1]>=16 for v in g):
        default=(16,True,4)
        import platform
        if (platform.system()=='Linux' and platform.machine()=='aarch64'
            and x.shape[0]>=256 and x.shape[1]>=128):
            default=(16,True,6)
    return build(*(schedule or default))
