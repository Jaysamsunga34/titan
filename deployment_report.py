"""Report on all fresh processes. Run after deployment_bench and import_study."""
import csv,json,statistics,math
from pathlib import Path
from statistics import median,geometric_mean
out=Path(__file__).resolve().parent/'deployment'
def read(name):
    return [json.loads(line) for line in (out/name).read_text().splitlines()]
samples=read('samples.jsonl')
fresh=read('first_install.jsonl')
assert len(fresh)==30 and len({(s['index'],s['mode']) for s in fresh})==30
imports=read('imports.jsonl')
assert len(samples)==90 and len(imports)==21
assert len({(s['index'],s['mode'],s['rep']) for s in samples})==90
assert all(len(s['ns'])==200 for s in samples)
rows=[]
for idx in range(15):
    subset=[s for s in samples if s['index']==idx]
    m,k,n=subset[0]['shape']
    row=dict(batch=m,K=k,N=n,model=subset[0]['family'])
    for mode in ('eager','wheel'):
        group=[s for s in subset if s['mode']==mode]
        assert len(group)==3
        for field in ('launch','first','torch','import','bind','call'):
            row[mode+'_'+field+'_ms']=median(s[field+'_ns'] for s in group)/1e6
        row[mode+'_us']=median(median(s['ns']) for s in group)/1000
        row[mode+'_p95_us']=median(sorted(s['ns'])[189] for s in group)/1000
    for s in fresh:
        if s['index']==idx:
            mode=s['mode']
            for field in ('launch','first','import','bind','install'):
                row[mode+'_fresh_'+field+'_ms']=s[field+'_ns']/1e6
    row['speedup']=row['eager_us']/row['wheel_us']
    row['max_error']=max(s['error'] for s in subset)
    saved=row['eager_us']-row['wheel_us']
    row['calls']=1+max(0,math.ceil((row['wheel_first_ms']-row['eager_first_ms'])*1000/saved)) if saved>0 else None
    rows.append(row)
with (out/'comparison.csv').open('w') as file:
    writer=csv.DictWriter(file,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
def table(head,body):
    return '<div><table><tr>'+''.join(f'<th>{h}</th>' for h in head.split('|'))+'</tr>'+''.join(
        '<tr>'+''.join(f'<td>{x}</td>' for x in r)+'</tr>' for r in body)+'</table></div>'
def med(key):
    return median(r[key] for r in rows if r[key]!=None)
def fmt(v): return f'{v:.3f}'
wins=sum(r['speedup']>1 for r in rows)
gain=geometric_mean(r['speedup'] for r in rows)
timings=[[name,*[fmt(med(mode+'_'+key)) for mode in ('eager','wheel')]] for name,key in
         [('Launch to first output (ms)','launch_ms'),('PyTorch import and thread setup (ms)','torch_ms'),
          ('Model ready to first output (ms)','first_ms'),('Warm call (µs)','us')]]
imp=[median(r['ns'] for r in imports if r['mode']==mode)/1e6 for mode in ('before','source','wheel')]
print('first install',[(mode,key,med(mode+'_fresh_'+key+'_ms')) for mode in ('wheel','eager') for key in ('launch','first','import','bind','install')])
print(timings,imp,wins,gain,med('calls'),max(r['max_error'] for r in rows))
print('wheel import/bind/ms',med('wheel_import_ms'),med('wheel_bind_ms'))
for r in rows:print(r['batch'],r['model'],r['eager_us'],r['wheel_us'],round(r['speedup'],2))
html=f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Titan M5 · packaged inference</title><style>
body{{max-width:1140px;margin:auto;padding:4vw;background:#f5f8fa;color:#173143;font:16px/1.55 system-ui}}
h1{{font-size:clamp(30px,5vw,56px);letter-spacing:-.046em;margin:.35em 0}}h2{{margin-top:2em}}
p{{max-width:80ch}}small{{color:#007061;font-weight:bold;letter-spacing:.14em}}
div{{overflow:auto;border-radius:10px}}table{{width:100%;font-size:14px;background:white;border-collapse:collapse;font-variant-numeric:tabular-nums}}
td,th{{padding:10px;text-align:right;white-space:nowrap;border-bottom:1px solid #dde7ef}}th{{background:#17394b;color:white}}td:first-child,th:first-child{{text-align:left}}tr:hover{{background:#dcf4e9}}</style>
<small>APPLE M5 / CPU FLOAT32 / ONE THREAD</small><h1>First launch and warm inference</h1>
<p>The installed wheel ran without a compiler on PATH. Across 15 fresh workloads, warm Titan beat eager PyTorch in {wins} and achieved a geometric mean speedup of {gain:.3f}×.</p>'''
html+='<h2>First use of a new installation</h2>'
html+=table('Median across 15 pairs|Eager|Titan wheel',[[key,*[fmt(med(mode+'_fresh_'+field+'_ms')) for mode in ('eager','wheel')]] for key,field in [('Launch to first output (ms)','launch'),('Model ready to first output (ms)','first'),('Titan import (ms)','import')]])
html+=f'<p>Each pair used one new installation directory, with an additional seed. Python startup includes one-time native loader costs. The separate offline install took a median {med("wheel_fresh_install_ms"):.2f} ms with PyTorch already present. There was no local compilation.</p>'
html+='<h2>New processes on an existing installation</h2>'
html+=table('Median across workloads|PyTorch eager|Titan wheel',timings)
html+=f'''<p>Launch starts before spawning Python and stops when the first result is signaled. Both methods initialize PyTorch and construct identical models. Model-ready time starts with the input and model in memory and includes Titan import, packing, verification and the first call. Process timings include operating system noise.</p>
<h2>Import after PyTorch</h2><p>A separate randomized study measured seven fresh processes per variant without generated bytecode caches. The wheel ships precompiled Python 3.11 bytecode. The previous source took {imp[0]:.3f} ms, the revised source {imp[1]:.3f} ms and the wheel {imp[2]:.3f} ms. The compiler version query now runs only when the source compiler needs it.</p>
<h2>First output · ms</h2>'''
html+=table('Batch|K|N|Family|Launch eager|Launch Titan|Ready eager|Ready Titan|Titan import|Bind + check',[[*list(r.values())[:4],*[fmt(r[k]) for k in ('eager_launch_ms','wheel_launch_ms','eager_first_ms','wheel_first_ms','wheel_import_ms','wheel_bind_ms')]] for r in rows])
family_times=[f"{fam} {median(s['first_ns'] for s in samples if s['family']==fam and s['mode']=='wheel')/1e6:.2f} ms" for fam in ('linear','mlp','residual')]
html+='<p>Residual graphs still require FX tracing. Median model-ready time on an existing installation across individual trials by family was '+', '.join(family_times)+'.</p>'
html+='<h2>Warm calls · µs</h2><p>Speedup equals eager median divided by Titan median. Calls estimates how many consecutive calls recover the model-ready startup difference, assuming fixed warm latency. A dash indicates no warm savings.</p>'
html+=table('Batch|K|N|Family|Eager|Titan|Eager p95|Titan p95|Speedup|Calls',[[*list(r.values())[:4],*[fmt(r[k]) for k in ('eager_us','wheel_us','eager_p95_us','wheel_p95_us','speedup')],r['calls'] or '—'] for r in rows])
html+=f'''<h2>Method and limits</h2><p>Python {samples[0]['python']}, PyTorch {samples[0]['torch']}, inference mode. Each of five unseen triples runs Linear K → N, ReLU MLP K → N → K and input residual. Three paired seeds per case in randomized order. All 120 processes used temporary home and working directories, isolated Python, disabled bytecode writes and empty executable search path. The installed artifact includes the Python bytecode and native kernel. File system caches were not flushed.</p>
<p>Each process timed 200 calls after 40 warmups. Rows use medians of three runs with nearest-rank p95. Maximum absolute error {max(s['error'] for s in samples+fresh):.3g}. A single machine and three startup observations per case limit generalization. PyTorch remains a runtime dependency.</p>'''
(out/'report.html').write_text(html)
