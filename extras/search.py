"""Replay a Gaussian-process lower confidence bound policy against measured trials."""
from pathlib import Path
import numpy as np
import json,statistics
root=Path(__file__).resolve().parents[1]
def read(name):
    return list(map(json.loads,(root/'research/large/results'/(name+'.jsonl')).read_text().splitlines()))
def key(r):return (r['family'],tuple(r['shape']))
trials=read('trials')
checked=read('checked')
fresh=read('recheck')
rows=[]
for group in sorted(set(map(key,fresh))):
    times={tuple(r['schedule']):r['ns'] for r in trials if key(r)==group}
    final={tuple(r['schedule']):r['median'] for r in fresh if key(r)==group}
    choices=list(times)
    X=np.array([[np.log2(max(1,s[0]))/3,s[1],len(s)==2] for s in choices])
    K=np.exp(-((X[:,None]-X[None,:])**2).sum(2))
    ids=[choices.index((16,True))]
    for cap in (1,4,8):
        while len(ids)<cap:
            y=np.log([times[choices[i]] for i in ids])
            cross=K[:,ids]
            A=np.linalg.solve(K[np.ix_(ids,ids)]+.05*np.eye(len(ids)),cross.T)
            lcb=(y-y.mean())@A-1.5*np.maximum(0,1-(cross*A.T).sum(1))**.5
            lcb[ids]=np.inf
            ids.append(int(np.argmin(lcb)))
        win=min((choices[i] for i in ids),key=times.get)
        rows.append(dict(group=group,cap=cap,chosen=win,regret=final[win]/min(final.values())-1))
out={}
for cap in (1,4,8):
    out[cap]={p:statistics.median(r['check_regret'] for r in checked if r['budget']==cap and r['policy']==p) for p in ('ridge','random','heuristic')}
    out[cap]['gp']=statistics.median(r['regret'] for r in rows if r['cap']==cap)
print(out)
(root/'release/search.json').write_text(json.dumps(dict(medians=out,results=rows),indent=2))
