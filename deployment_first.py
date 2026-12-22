"""One previously unused installation per case. Includes platform loader costs."""
import os,json,subprocess,tempfile,random,sys
from pathlib import Path
from deployment_bench import clock,cases
root=Path(__file__).resolve().parent
out=root/'deployment'
wheel=next(out.glob('titan_m5-*-cp311-*.whl'))
rng=random.Random(42377)
with (out/'first_install.jsonl').open('w') as file:
    ids=list(range(len(cases)))
    rng.shuffle(ids)
    for idx in ids:
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'installed'
            t=clock()
            subprocess.run(['uv','pip','install','--quiet','--offline','--no-deps','--no-cache',
                            '--target',str(target),str(wheel)],check=True)
            install=clock()-t
            modes=['eager','wheel']
            rng.shuffle(modes)
            for mode in modes:
                cmd=[sys.executable,'-IB',str(root/'deployment_bench.py'),str(idx),mode,'4',str(target)]
                env=dict(os.environ,PATH='/nonexistent',HOME=tmp,OMP_NUM_THREADS='1')
                t=clock()
                with subprocess.Popen(cmd,cwd=tmp,env=env,stdout=subprocess.PIPE,text=True) as child:
                    marker=child.stdout.readline()
                    launch=clock()-t
                    assert marker.strip()=='ready'
                    result=json.loads(child.stdout.readline())
                    assert child.wait()==0
                print(json.dumps(dict(**result,launch_ns=launch,install_ns=install if mode=='wheel' else 0)),file=file,flush=True)
