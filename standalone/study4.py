import sys,time,struct,json,random,subprocess,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
import numpy as np
import torch
from torch import nn
from export_cnn import export_cnn
torch.set_num_threads(1)
clock=time.perf_counter_ns
from cases4 import cases
def request(proc,x):
    start=clock()
    proc.stdin.write(struct.pack('<I',len(x))+x)
    proc.stdin.flush()
    length,ns=struct.unpack('<IQ',proc.stdout.read(12))
    raw=proc.stdout.read(length)
    assert len(raw)==length
    return np.frombuffer(raw,np.float32),ns,clock()-start

@torch.inference_mode()
def run():
    rng=random.Random(1230)
    with (root/'v4/samples.jsonl').open('w') as log,tempfile.TemporaryDirectory() as tmp:
        for rep in range(3):
            for idx,(name,shape,make) in enumerate(cases):
                seed=4310+rep*100+idx
                torch.manual_seed(seed)
                net=make().eval()
                xs=[torch.randn(*shape) for _ in range(4)]
                cal=torch.randn(16,*shape[1:],generator=torch.Generator().manual_seed(seed+30000))
                data=[x.numpy().tobytes() for x in xs]
                refs=[net(x).flatten().numpy() for x in xs]
                samples={m:[] for m in ('torch','fp','dynamic','static')}
                rec=dict(name=name,shape=shape,seed=seed,model=str(net),torch_version=torch.__version__)
                processes={}
                order=list(samples)
                rng.shuffle(order)
                for m in order:
                    path=Path(tmp)/m
                    if m=='torch':
                        torch.save(net.state_dict(),path)
                        cmd=[sys.executable,'-IB',root/'server4.py',str(idx),path]
                    else:
                        export_cnn(net,xs[0],path,int8=m!='fp',calibration=cal if m=='static' else None)
                        cmd=[root/'titan',path,'--profile']
                    rec[m+'_bytes']=path.stat().st_size
                    start=clock()
                    p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,env={'PATH':'/nonexistent'})
                    processes[m]=p
                    y,_,_=request(p,data[0])
                    rec[m+'_first']=clock()-start
                    if name=='wave-small' and rep==0 and m!='torch':
                        (root/'v4'/f'{m}.titan').write_bytes(path.read_bytes())
                        (root/'v4/input.f32').write_bytes(data[0])
                        (root/'v4'/f'{m}.f32').write_bytes(y.tobytes())
                errors={m:[] for m in processes}
                trips={m:[] for m in processes}
                order=list(samples)
                for i in range(120):
                    rng.shuffle(order)
                    j=i%4
                    for m in order:
                        y,ns,total=request(processes[m],data[j])
                        if i>=20:trips[m].append(total)
                        if i<4:
                            assert np.isfinite(y).all()
                            if m in ('torch','fp'):np.testing.assert_allclose(y,refs[j],atol=1e-5,rtol=1e-4)
                            errors[m].append((y-refs[j]).astype(float))
                        if i>=20:samples[m].append(ns)
                for m,p in processes.items():
                    p.stdin.close()
                    assert p.wait()==0
                    e=np.concatenate(errors[m])
                    rec[m+'_max']=float(np.abs(e).max())
                    rec[m+'_sq']=float(e@e)
                ref=np.concatenate(refs).astype(float)
                rec.update(count=len(ref),energy=float(ref@ref),ns=samples,trips=trips)
                print(json.dumps(rec),file=log,flush=True)
                print(rep,name,flush=True)
if __name__=='__main__':run()
