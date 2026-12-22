"""Rank on one OS, score on the other with matching model and shape."""
import json,statistics as stats,math
from pathlib import Path
root=Path(__file__).parent
mac,linux=[json.loads((root/(name+'-transfer.json')).read_text()) for name in ('darwin','linux')]
assert mac['system']=='Darwin' and linux['system']=='Linux'
assert mac['configs']==linux['configs'] and len(mac['cases'])==len(linux['cases'])==12
lines=['# Schedule transfer on Apple M5','',
'The two systems use the same M5 processor. Linux runs inside Docker Desktop. For each FP32 shape and model, rank four schedules by median latency on the source OS and score that winner on the other OS. Each schedule receives five warmups and 28 measurements in randomized order. Regret is target latency divided by the best target median minus one. This measures OS and toolchain transfer on known shapes. It does not establish new-shape or different-chip generalization.','']
for src,dst in [(mac,linux),(linux,mac)]:
    regret=[]
    rows=[]
    for a,b in zip(src['cases'],dst['cases']):
        assert a['shape']==b['shape'] and a['model']==b['model']
        assert all(len(x)==28 and all(math.isfinite(y) and y>0 for y in x) for x in a['us']+b['us'])
        x,y=[list(map(stats.median,r['us'])) for r in [a,b]]
        i=x.index(min(x))
        regret.append(y[i]/min(y)-1)
        rows.append(f"| {a['model']} | {' × '.join(map(str,a['shape']))} | {src['configs'][i]} | {y[i]:.2f} | {min(y):.2f} | {regret[-1]:.2%} |")
    lines.extend([f"## {src['system']} → {dst['system']}",'',f"Matched {regret.count(0)}/12 winners. Median regret {stats.median(regret):.2%}, worst {max(regret):.2%}.",'','| Model | Dimensions | Width, packing, rows | Target µs | Best µs | Regret |','|---|---|---|---:|---:|---:|',*rows,''])
(root/'transfer.md').write_text('\n'.join(lines))
