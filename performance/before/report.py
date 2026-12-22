"""Offline, data-driven report. No remote assets."""
import json
from html import escape
from statistics import median
from demo import example
from tuning import DATA,ENV
import titan

def load(name):
    path=DATA/(name+'.jsonl')
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

def table(head,rows):
    if not rows: return '<p>Measurement unavailable.</p>'
    return '<div><table><tr>'+''.join(f'<th>{escape(h)}</th>' for h in head.split('|'))+'</tr>'+''.join(
        '<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'

def pre(s):
    return '<pre>'+escape(str(s))+'</pre>'

bench=load('bench')
trials=load('trials')
policies=load('policies')
checked=load('checked')
if checked and [{k:v for k,v in r.items() if not k.startswith('check_')} for r in checked]==policies:
    policies=checked
net,x=example()
a,b=[titan.compile(net,(x,),opt_level=i) for i in (0,2)]
parts=['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Titan · CPU inference</title><style>
body{max-width:1080px;margin:auto;background:#f4f6f8;color:#152b42;padding:4vw;font:16px/1.55 system-ui}
h1{font-size:clamp(38px,5vw,68px);letter-spacing:-.05em;margin:0}h2{margin-top:44px}
p{max-width:75ch}div,pre{overflow:auto;border-radius:10px}pre{background:#10273a;color:#b3f2d9;padding:20px}
table{background:white;border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:9px;text-align:right;white-space:nowrap;border-bottom:1px solid #dee6ec}
th{background:#154a54;color:white}td:first-child,th:first-child{text-align:left}
small{color:#165f63;letter-spacing:.14em;font-weight:bold}summary{cursor:pointer;padding:12px}
</style><small>TITAN / CPU INFERENCE</small><h1>From graph to kernel</h1>
<p>Single-thread pilot. Speedup equals eager median divided by Titan median. Values below 1 mean a slowdown.</p>''']
methods=['eager','inductor','O0','O1','O2','O3']
groups=sorted(set((r['family'],r['batch']) for r in bench))
rows=[]
for family,m in groups:
    d={r['method']:r for r in bench if (r['family'],r['batch'])==(family,m)}
    rows.append([family,m,*[round(d[k]['median']/1000,2) if k in d else '—' for k in methods],
                 f"{d['O3']['speedup']:.2f}×" if 'O3' in d else '—'])
parts+=['<h2>Warm latency · µs</h2>',table('Network|Batch|Eager|Inductor|O0|O1|O2|O3|O3 speedup',rows),
        '<p>200 calls after 30 warmups. Native rows reuse allocated buffers and include the ctypes bridge. Setup includes overlapping stages. Cache hits skip Clang. Break-even counts include setup.</p>',
        '<details><summary>Latency breakdown and scratch storage</summary>',
        table('Model|Batch|Method|Median µs|p95 µs|Examples/s|Setup ms|Emit + pack ms|Build ms|Load ms|Search ms|Hit|Slots|Bytes|Break-even calls',
        [[r['family'],r['batch'],r['method'],round(r['median']/1000,3),round(r['p95']/1000,3),round(r['examples_s']),
        *[round(r[k],3) if k in r else '—' for k in ['setup_ms','emit_pack_ms','compile_ms','load_ms','search_ms']],
        *[r.get(k,'—') for k in ['cache_hit','slots','scratch','break_even']]] for r in sorted(bench,key=lambda r:(r['family'],r['batch'],r['method']))]),'</details>']
parts+=['<h2>Held-out schedule search</h2><p>Median across seeds. Checked runs use a separate 300-call interleaved sweep for both the frozen choice and exhaustive minimum. Unchecked runs compare fresh timings against the initial minimum and can have negative regret. Wall trials use a populated artifact cache. Candidate-count trials replay the same measured pool.</p>']
if policies:
    parts.append(f"<p>Training collection and fit {policies[0]['training_ms']/1000:.2f} s. Wall budget {policies[0]['wall_ms']} ms. Schedule entries give tile width and packing. A third false flag disables fusion.</p>")
rows=[]
for family,shape in sorted(set((r['family'],tuple(r['shape'])) for r in policies)):
    for cap in (1,4,8,'wall'):
        group=[r for r in policies if r['family']==family and tuple(r['shape'])==shape and r['budget']==cap]
        row=[family,shape,cap]
        for policy in ('ridge','heuristic','random'):
            sub=[r for r in group if r['policy']==policy and 'ns' in r]
            row.append(f"{median(r.get('check_ns',r['ns']) for r in sub)/1000:.2f} / {median(r.get('check_regret',r['regret']) for r in sub):+.0%}" if sub else '—')
        rows.append(row)
parts.append(table('Family|M, K, N|Cap|Ridge µs / regret|Fixed|Random',rows))
if policies:
    r=policies[0]
    parts+=['<h3>First held-out prediction · initial measurements</h3>',pre(f"Rank {r['ranked']}\nChosen {r.get('chosen')}"),
        table('Schedule|Native ns|Max error|Scratch B',[[t['schedule'],t['ns'],f"{t['error']:.3g}",t['bytes']] for t in trials if t['shape']==r['shape'] and t['family']==r['family']])]
parts+=['<h2>Fusion · 8 × 64 → 128 → 10</h2>']
for name,p in [('O0',a),('O2',b)]:
    parts+=[f'<h3>{name} · {p.bytes:,} scratch bytes</h3>',pre('\n'.join(map(str,p.graph))),
            table('Value|Byte offset|Reserved B|First step|Last use',[[i,4*o,4*l,s,e] for i,(o,l,s,e) in p.layout.items()]),
            '<details><summary>Generated C++</summary>',pre(p.source.read_text()),'</details>']
ablations=load('ablate')
parts+=['<h2>One change at a time</h2><p>Small synthetic graphs, 201 warm calls per variant. These paired medians are sensitive to timing noise.</p>',
        table('Pass|Enabled|Slots|Bytes|Median ns|Max error',[[r[k] for k in ('name','enabled','slots','bytes','ns','error')] for r in ablations])]
for r in ablations:
    parts.append(f"<details><summary>{r['name']} enabled = {r['enabled']}</summary>"+pre(r['ir'])+pre(r['code'])+'</details>')
parts+=['<h2>Environment</h2>',pre('\n'.join(map(str,bench[0]['env'] if bench else ENV)))]
(DATA/'report.html').write_text('\n'.join(parts))
print(DATA/'report.html')
