import sys,time,struct,json,random,subprocess,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
import numpy as np
import torch
from torch import nn
from export_model import export
torch.set_num_threads(1)
clock=time.perf_counter_ns
cases=[
 ('signal-a',(2,5,257),lambda:nn.Conv1d(5,17,7,padding=3)),
 ('signal-b',(4,19,193),lambda:nn.Sequential(nn.Conv1d(19,48,5,stride=2,padding=2),nn.ReLU())),
 ('signal-c',(3,64,129),lambda:nn.Conv1d(64,96,3,bias=False)),
 ('image-a',(2,3,31,35),lambda:nn.Sequential(nn.Conv2d(3,24,3,padding=1),nn.ReLU())),
 ('image-b',(3,17,23,27),lambda:nn.Conv2d(17,53,(3,5),stride=(2,1),padding=(1,2))),
 ('image-c',(2,64,19,21),lambda:nn.Conv2d(64,96,1)),
 ('linear',(72,179),lambda:nn.Sequential(nn.Linear(179,257))),
 ('mlp',(104,248),lambda:nn.Sequential(nn.Linear(248,408),nn.ReLU(),nn.Linear(408,248)))]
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
    rng=random.Random(712)
    with (root/'v2/samples.jsonl').open('w') as log,tempfile.TemporaryDirectory() as tmp:
        for rep in range(3):
            for idx,(name,shape,make) in enumerate(cases):
                seed=712+rep*100+idx
                torch.manual_seed(seed)
                net=make().eval()
                xs=[torch.randn(*shape) for _ in range(4)]
                data=[x.numpy().tobytes() for x in xs]
                refs=[net(x).flatten().numpy() for x in xs]
                samples={m:[] for m in ('torch','fp','w8')}
                rec=dict(name=name,shape=shape,seed=seed,model=str(net),torch_version=torch.__version__)
                processes={}
                for m in ['fp','w8']:
                    path=Path(tmp)/m
                    export(net,xs[0],path,quantize=m=='w8')
                    rec[m+'_bytes']=path.stat().st_size
                    cmd=[root/'titan',path]
                    start=clock()
                    p=subprocess.Popen(cmd+['--profile'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,env={'PATH':'/nonexistent'})
                    processes[m]=p
                    y,_,_=request(p,data[0])
                    rec[m+'_first']=clock()-start
                    if name=='signal-b' and rep==0:
                        (root/'v2'/f'{m}.titan').write_bytes(path.read_bytes())
                        (root/'v2/input.f32').write_bytes(data[0])
                        (root/'v2'/f'{m}.f32').write_bytes(y.tobytes())
                errors={m:[] for m in processes}
                trips={m:[] for m in processes}
                order=list(samples)
                for i in range(120):
                    rng.shuffle(order)
                    j=i%4
                    for m in order:
                        if m=='torch':
                            t=clock();net(xs[j]);ns=clock()-t
                        else:
                            y,ns,total=request(processes[m],data[j])
                            if i>=20:trips[m].append(total)
                            if i<4:
                                assert np.isfinite(y).all()
                                if m=='fp':np.testing.assert_allclose(y,refs[j],atol=1e-5,rtol=1e-4)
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
