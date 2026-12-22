"""Offline research evaluation. No clinical use."""
import sys,os,csv,ast,zipfile,json,subprocess,tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
root=Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0,str(root.parent/'standalone'))
from export_cnn import export_cnn
torch.manual_seed(417)
torch.set_num_threads(3)
classes=['NORM','MI','STTC','CD','HYP']
codes={r['']:r['diagnostic_class'] for r in csv.DictReader(open('data/scp_statements.csv')) if r['diagnostic']=='1.0'}
rows=list(csv.DictReader(open('data/ptbxl_database.csv')))
z=zipfile.ZipFile('data/archive.zip')
prefix=next(n for n in z.namelist() if n.endswith('00001_lr.dat')).split('records100/')[0]
signals=np.empty((len(rows),12,1000),np.int16)
labels=[]; splits=[]; patients={}
for i,r in enumerate(rows):
    pid=r['patient_id']
    fold=int(r['strat_fold'])
    assert patients.setdefault(pid,fold)==fold
    splits.append(fold)
    labels.append([int(c in {codes.get(k) for k in ast.literal_eval(r['scp_codes'])}) for c in classes])
    stem=prefix+r['filename_lr']
    header=z.read(stem+'.hea').decode().splitlines()
    assert header[0].split()[1:4]==['12','100','1000']
    assert all(l.split()[1]=='16' and float(l.split()[2].split('(')[0])==1000 for l in header[1:13])
    a=np.frombuffer(z.read(stem+'.dat'),'<i2').reshape(1000,12)
    assert np.array_equal(a.sum(0)%65536,[int(l.split()[6])%65536 for l in header[1:13]])
    signals[i]=a.T
x=torch.from_numpy(signals)
y=torch.tensor(labels,dtype=torch.float32)
folds=torch.tensor(splits)
train,valid,test=[torch.where(m)[0] for m in (folds<=8,folds==9,folds==10)]
print('counts',len(rows),len(patients),len(train),len(valid),len(test),y.sum(0),flush=True)
def inputs(ids):
    a=x[ids].float()/1000
    return (a-a.mean(-1,keepdim=True)).contiguous()
net=nn.Sequential(nn.Conv1d(12,32,15,4,7,bias=False),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),
 nn.Conv1d(32,64,9,2,4,bias=False),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2),
 nn.Conv1d(64,96,5,1,2,bias=False),nn.BatchNorm1d(96),nn.ReLU(),
 nn.Conv1d(96,96,3,1,1,bias=False),nn.BatchNorm1d(96),nn.ReLU(),
 nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(96,5))
def auc(t,v):
    res=[]
    for target,score in zip(t.T,v.T):
        _,idx,cnt=np.unique(score,return_inverse=True,return_counts=True)
        ranks=(np.cumsum(cnt)-(cnt-1)/2)[idx]
        n=target.sum()
        res.append(float((ranks[target==1].sum()-n*(n+1)/2)/(n*(len(target)-n))))
    return res
@torch.no_grad()
def predict(ids):return torch.cat([net(inputs(i)) for i in ids.split(128)]).numpy()
opt=torch.optim.AdamW(net.parameters(),lr=.003)
best=-1
resume='--evaluate' in sys.argv
if resume:
    prev=json.loads(Path('ecg.json').read_text())
    best,selected=prev['validation_auc'],prev['selected']
for epoch in range(0 if resume else 10):
    if epoch in (6,8):opt.param_groups[0]['lr']*=.3
    net.train()
    for ids in train[torch.randperm(len(train))].split(128):
        opt.zero_grad()
        loss=nn.functional.binary_cross_entropy_with_logits(net(inputs(ids)),y[ids])
        loss.backward();opt.step()
    net.eval()
    score=np.mean(auc(y[valid].numpy(),predict(valid)))
    print(epoch,score,flush=True)
    if score>best:
        best=score;selected=epoch+1
        torch.save(net.state_dict(),'data/best.pt')
net.load_state_dict(torch.load('data/best.pt',weights_only=True))
net.eval()
if resume:
    cal=inputs(torch.load('data/cal.pt',weights_only=True)) if Path('data/cal.pt').exists() else None
else:
    calibration_ids=train[torch.randperm(len(train))[:256]]
    torch.save(calibration_ids,'data/cal.pt')
    cal=inputs(calibration_ids)
ref=predict(test)
target=y[test].numpy()
result=dict(classes=classes,patients=len(patients),records=len(rows),split=list(map(len,(train,valid,test))),selected=selected,validation_auc=float(best),test_positives=target.sum(0).tolist(),methods={})
predictions={}
for mode in ['torch','fp','dynamic','static']:
    out=ref
    if mode!='torch':
        path=Path('data')/(mode+'.titan')
        if not resume: export_cnn(net,cal[:1],path,mode!='fp',calibration=cal if mode=='static' else None)
        with tempfile.TemporaryDirectory(dir='data') as tmp:
            f=Path(tmp)/'x'
            inputs(test).numpy().tofile(f)
            out=np.frombuffer(subprocess.check_output([root.parent/'standalone/titan',path,f]),np.float32).reshape(ref.shape)
    assert np.isfinite(out).all()
    if mode=="fp": np.testing.assert_allclose(out,ref,atol=1e-5,rtol=0)
    predictions[mode]=out
    a=auc(target,out)
    result['methods'][mode]=dict(auc=a,macro=float(np.mean(a)),max_abs=float(np.max(np.abs(ref-out))),relative_rms=float(np.linalg.norm(ref-out)/np.linalg.norm(ref)),changed_at_zero=int(((ref>=0)!=(out>=0)).sum()))
    print(mode,result['methods'][mode],flush=True)
ids=np.array([rows[i]['patient_id'] for i in test.tolist()])
unique,inverse=np.unique(ids,return_inverse=True)
result['test_patients']=len(unique)
rng=np.random.default_rng(417)
weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=1000)[:,inverse]
boot={}
for mode,pred in predictions.items():
    scores=[]
    for label,val in zip(target.T,pred.T):
        order=np.argsort(val)
        start=np.r_[0,1+np.flatnonzero(np.diff(val[order]))]
        pos=np.add.reduceat(weights[:,order]*label[order],start,axis=1)
        neg=np.add.reduceat(weights[:,order]*(1-label[order]),start,axis=1)
        scores.append((pos*(neg.cumsum(1)-neg*.5)).sum(1)/(pos.sum(1)*neg.sum(1)))
    boot[mode]=np.mean(scores,axis=0)
    result['methods'][mode]['macro_ci']=np.quantile(boot[mode],[.025,.975]).tolist()
    result['methods'][mode]['paired_delta_ci']=np.quantile(boot[mode]-boot['torch'],[.025,.975]).tolist()
destination=Path(sys.argv[sys.argv.index('--output')+1]) if '--output' in sys.argv else Path('ecg.json')
destination.write_text(json.dumps(result,indent=2))
