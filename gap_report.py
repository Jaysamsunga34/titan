"""Offline report for the performance campaign."""
from collections import defaultdict
from statistics import median,geometric_mean
from pathlib import Path
import csv,json,math

root=Path(__file__).parent/'performance'
def read(name):
    return list(map(json.loads,(root/name).read_text().splitlines()))

def table(headers,rows):
    return '<div><table><thead><tr>'+''.join(f'<th>{x}</th>' for x in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

samples=read('final.jsonl')
groups=defaultdict(dict)
for r in samples:
    assert len(r['ns'])==100
    groups[tuple(r['shape']),r['family']][r['method'],r['repeat']]=r
assert len(groups)==21 and len(samples)==252
headers=['Batch','K','N','Model','PyTorch µs','Old O3 µs','New O3 µs','Bound µs','Old / new','Torch / new','New p95 µs','Setup ms','Max error','Break-even calls']
rows=[]
wins=[]
for (shape,family),group in sorted(groups.items()):
    def med(key,field='median'):
        return median(group[key,i][field] for i in range(3))/1000
    e,o,n,b=[med(k) for k in ('eager','previous','current','bound')]
    now=group['current',0]
    rows.append([*shape,family,e,o,n,b,o/n,e/n,med('current','p95'),now['setup_ns']/1e6,now['error'],math.ceil(now['setup_ns']/1000/(e-n)) if e>n else '—'])
    wins.append(sum(group['current',i]['median']<group['eager',i]['median'] for i in range(3)))
with (root/'comparison.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(headers)
    writer.writerows(rows)
summary=[]
for family in ('linear','mlp','residual','all'):
    sub=[r for r in rows if family=='all' or r[3]==family]
    summary.append([family,len(sub),sum(r[9]>1 for r in sub),*[f'{geometric_mean(r[i] for r in sub):.2f}×' for i in (8,9)]])
print(summary)
print('wins all rounds',wins.count(3),'max error',max(r[12] for r in rows))
print('setup ms',median(r[11] for r in rows))
for r in rows:print(*r[:4],*[round(v,2) for v in r[4:7]],round(r[9],2))
profile=[]
for item in read('profile.jsonl'):
    d={k:median(v)/1000 for k,v in item['ns'].items()}
    profile.append([*item['shape'],*[f'{d[k]:.2f}' for k in ['eager','end','native','bind','copy']]])
html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Titan · Large batch performance</title><style>
body{max-width:1220px;margin:auto;padding:4vw;font:16px/1.55 system-ui;background:#f7f8fa;color:#172c3f}
h1{font-size:clamp(32px,5vw,56px);letter-spacing:-.045em;line-height:1.08;margin:.45em 0}
h2{margin-top:2em}p{max-width:83ch}small{color:#00675a;font-weight:bold;letter-spacing:.13em}
div{overflow:auto;border-radius:10px}table{width:100%;background:white;font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse}
th,td{padding:9px;text-align:right;white-space:nowrap;border-bottom:1px solid #dfe7ed}
th{background:#16384b;color:white}td:first-child,th:first-child{text-align:left}tr:hover{background:#e3f5f0}
strong{color:#076655}em{color:#a4391b;font-style:normal}</style>
<small>TITAN / APPLE M5 / CPU FLOAT32</small><h1>Large-batch inference</h1>
<p>Final evaluation on seven fresh matrix shapes across three model families. Speedups are geometric means of paired warm end-to-end latency ratios. A ratio above 1 favors the new Titan O3.</p>'''
html+=table(['Family','Cases','Wins vs eager','Previous / new','PyTorch / new'],summary)
html+=f'''<p>Titan won all three rounds against eager PyTorch on {wins.count(3)} of 21 workloads. Setup includes tracing, code generation, compilation or cache loading and schedule search. It is excluded from warm latency. These results apply to this Mac and these synthetic networks.</p>
<h2>Where time went before optimization</h2>
<p>Development linear layers, median µs. Bound calls include ctypes and output copy. Binding and a separate PyTorch buffer copy are diagnostic measurements and cannot be added to the bound time to reconstruct total latency.</p>'''
html+=table(['Batch','K','N','PyTorch','Old O2','Bound','Bind only','Copy only'],profile)
html+='''<p>The previous kernels spent most of the call in native execution. The new kernel transposes a panel of 32 input rows into scratch, uses four Arm SME matrix tiles, adds bias and applies fused ReLU before storing. It writes the returned value straight to output. For a terminal input residual it also adds the skip connection inside the final store loop.</p>
<h2>Every held-out case</h2><p>Blue-green ratios favor Titan. Each cell shows the median of three round statistics. Bound uses fixed buffers. Other latency columns include allocation. Setup is one observation per case. Break-even divides observed setup by per-call savings against eager, rounded up. A dash means no savings.</p>'''
display=[]
for row in rows:
    tag='strong' if row[9]>1 else 'em'
    display.append([*row[:4],*[f'{v:.2f}' for v in row[4:9]],f'<{tag}>{row[9]:.3f}×</{tag}>',f'{row[10]:.2f}',f'{row[11]:.1f}',f'{row[12]:.2g}',row[13]])
html+=table(headers,display)
html+=f'''<h2>Method</h2><p>PyTorch {samples[0]['torch']}, inference mode, one Torch intra-op thread and one generated CPU thread. Seed 6207. Linear is K → N. MLP is K → N → K with ReLU. Residual adds the input. All implementations share weights and inputs within each case. The previous selector uses the frozen pre-change policy. All choices are fixed before evaluation. Each round shuffles workloads and methods, then uses 20 warmups and 100 measured invocations per method. p95 uses nearest rank. Maximum absolute error {max(r[12] for r in rows):.3g}. Tolerances are 1e-5 absolute and 1e-4 relative.</p>'''
html+='<h2>What changed after the first evaluation</h2><p>In an earlier set of 21 different workloads the first matrix kernel won 16, including only two of seven residual cases. That set became development data. The table above uses a new set selected before testing the updated code.</p>'
if (root/'residual.jsonl').exists():
    paired=read('residual.jsonl')
    html+=f'<p>Paired reruns on the seven earlier residual shapes isolated the final addition. Across 300 shuffled warm calls per variant, folding the add into the stores gave {geometric_mean(r["speedup"] for r in paired):.2f}× geometric mean speedup.</p>'
    html+=table(['Batch','K','N','Separate µs','Fused µs','Gain'],[[*r['shape'],*[round(median(r['ns'][key])/1000,2) for key in ('separate','fused')],round(r['speedup'],2)] for r in paired])
(root/'report.html').write_text(html)
