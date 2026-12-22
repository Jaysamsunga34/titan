"""Isolate import overhead after torch import. No pyc files for any variant."""
import sys,tempfile,shutil,subprocess,random,json
from pathlib import Path
root=Path(__file__).resolve().parent
out=root/'deployment'
with tempfile.TemporaryDirectory() as tmp,(out/'imports.jsonl').open('w') as log:
    paths={k:Path(tmp)/k for k in ('before','source','wheel')}
    for k,p in paths.items():
        if k=='wheel':
            shutil.copytree(root/'build/installed/titan_m5',p/'titan_m5',ignore=shutil.ignore_patterns('__pycache__'))
        else:
            p.mkdir()
            for name in ('titan','reusable','sme','ir','microkernel','backend'):
                src=out/'backend_before.py' if k=='before' and name=='backend' else out/'first/ir.py' if k=='before' and name=='ir' else root/(name+'.py')
                shutil.copyfile(src,p/(name+'.py'))
    rng=random.Random(270)
    for rep in range(7):
        order=list(paths)
        rng.shuffle(order)
        for k in order:
            name='titan_m5' if k=='wheel' else 'titan'
            code=f'import torch,sys,time;sys.path.insert(0,{str(paths[k])!r});t=time.perf_counter_ns();import {name};print(time.perf_counter_ns()-t)'
            ns=int(subprocess.check_output([sys.executable,'-IB','-c',code],cwd=tmp))
            print(json.dumps(dict(rep=rep,mode=k,ns=ns)),file=log,flush=True)
