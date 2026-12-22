"""Produce a standalone report using only the two completed experiments."""
from pathlib import Path
from collections import defaultdict
from statistics import median,geometric_mean
import json,csv

root=Path(__file__).resolve().parent/'research'
def read(path):
    return list(map(json.loads,(root/path).read_text().splitlines()))

policies=read('large/results/checked.jsonl')
raw=read('holdout.jsonl')
assert len(policies)==720 and len(raw)==270
assert len(read('large/results/trials.jsonl'))==120
assert len(read('large/results/recheck.jsonl'))==72
groups=defaultdict(dict)
for r in raw:
    key=tuple(r['shape']),r['family']
    assert len(r['ns'])==100
    groups[key].setdefault(r['method'],[]).append(r)
assert len(groups)==18
def table(headers,rows):
    return '<div><table><tr>'+''.join(f'<th>{x}</th>' for x in headers)+'</tr>'+''.join(
        '<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'

methods=['eager','old2','new2','old3','new3']
rows=[]
for (shape,family),d in sorted(groups.items()):
    assert all(len(d[k])==3 for k in methods)
    times={k:median(r['median'] for r in d[k])/1000 for k in methods}
    row=[*shape,family,*[round(times[k],3) for k in methods],
         times['old2']/times['new2'],times['old3']/times['new3'],times['eager']/times['new3'],
         tuple(d['new3'][0]['schedule'])]
    rows.append(row)
headers=['M','K','N','Model','Eager','Old O2','New O2','Old O3','New O3','O2 gain','O3 gain','Eager / O3','New O3 schedule']
with (root/'summary.csv').open('w') as out:
    writer=csv.writer(out)
    writer.writerow(headers)
    writer.writerows(rows)
big=[r for r in rows if r[0]>=32]
summary=[]
for col,name in [(9,'O2 vs previous O2'),(10,'O3 vs previous O3'),(11,'O3 vs eager')]:
    gains=[r[col] for r in big]
    summary.append([name,f'{geometric_mean(gains):.2f}×',sum(v>1 for v in gains),f'{min(gains):.2f}×',f'{max(gains):.2f}×'])
print(summary)
for r in rows: print(r[:4],*[round(x,2) for x in r[4:12]],r[-1])
regrets=[]
for cap in (1,4,8,'wall'):
    line=[cap if cap!='wall' else '25 ms']
    for policy in ('ridge','heuristic','random'):
        selected=[r for r in policies if r['budget']==cap and r['policy']==policy]
        assert len(selected)==60
        line.append(f"{median(r['check_regret'] for r in selected if 'chosen' in r):.1%}")
    regrets.append(line)
error=max(r.get('error',0) for r in raw)
print('max error',error)
html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Titan · Generalization study</title><style>
body{max-width:1180px;margin:auto;padding:4vw;font:16px/1.55 system-ui;background:#f6f7fa;color:#192e44}
h1{font-size:clamp(30px,5vw,60px);line-height:1.1;letter-spacing:-.04em}h2{margin-top:2em}
p{max-width:82ch}small{color:#006659;font-weight:700;letter-spacing:.13em}
div{overflow:auto;border-radius:9px}table{width:100%;background:white;font-size:14px;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:10px;text-align:right;white-space:nowrap;border-bottom:1px solid #dde5ef}
th{background:#173c50;color:white}td:first-child,th:first-child{text-align:left}tr:hover{background:#def1ec}
</style><small>TITAN / APPLE M5 / SINGLE THREAD</small><h1>Inference on unseen shapes</h1>
<p>Three model families, six new shapes and three randomized rounds. The table below covers the 15 cases with batch size 32 or larger. Ratios above 1 mean the updated compiler was faster.</p>'''
html+=table(['Comparison','Geometric mean','Wins / 15','Worst','Best'],summary)
html+='<h2>End-to-end latency · µs</h2><p>Each cell is the median of three round medians. Each round shuffled methods for 20 warmups and 100 timed calls. All methods shared inputs and parameters. Setup and search are excluded. Schedules list column width, packing and optional row count. Batch 8 is a small-batch control.</p>'
html+=table(headers,[r[:9]+[f'{v:.2f}×' for v in r[9:12]]+[r[-1]] for r in rows])
html+=f'''<p>Maximum absolute error against eager PyTorch was {error:.3g}. O2 isolates the kernel change. O3 compares complete policies, including changes in training data, candidate selection and timing. The model alone cannot explain O3 gains.</p>
<h2>Larger study · original compiler</h2>
<p>Six training shapes, three previously studied test shapes, two test families and ten seeds. The 120 schedule measurements led to 720 policy records. Median regret is the selected schedule's latency divided by the exhaustive best, minus one. Lower is better.</p>'''
html+=table(['Budget','Ridge','Fixed','Random'],regrets)
html+='''<p>The 25 ms search uses a populated cache. Deterministic choices repeat across seeds. The independent check interleaves 300 calls per candidate. These test shapes appeared in the pilot. Only the upper comparison uses fresh workloads. Results reflect one machine and are sensitive to frequency and background activity.</p>'''
(root/'report.html').write_text(html)
