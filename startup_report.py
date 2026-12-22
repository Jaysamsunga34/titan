"""Summarize paired medians and model-ready break-even estimates."""
import csv,json,math
from statistics import median,geometric_mean
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent/'startup'
def read(name):
    return list(map(json.loads,(root/(name+'.jsonl')).read_text().splitlines()))
cold=read('cold')
warm=read('warm')
resident=read('resident')
assert len(cold)==45 and len(warm)==135 and len(resident)==105
assert all(len(r['ns'])==100 for r in warm)
def crossover(first,base,latency,eager):
    if latency>=eager: return None,None
    calls=1+max(0,math.ceil((first-base)/(eager-latency)))
    return calls,(first+(calls-1)*latency)/1e6
rows=[]
for i in range(15):
    c={r['mode']:r for r in cold if r['case']==i}
    w=[r for r in warm if r['case']==i]
    res=[r for r in resident if r['case']==i]
    assert len(res)==7 and len(c)==3
    def med(method,item):
        values=[r[item] for r in w if r['method']==method]
        assert len(values)==3
        return median(values)
    base=c['eager']['first']
    eager,old,new=[med(m,'median') for m in ('eager','previous','resident')]
    row=dict(batch=w[0]['shape'][0],K=w[0]['shape'][1],N=w[0]['shape'][2],model=w[0]['family'],
             eager_first_ms=base/1e6,previous_first_ms=med('previous','first')/1e6,
             import_ms=c['installed']['import_ns']/1e6,
             eager_us=eager/1000,previous_us=old/1000,titan_us=new/1000,
             p95_us=med('resident','p95')/1000,speedup=eager/new,previous_over_new=old/new,
             max_error=med('resident','error'),old_setup_ms=med('previous','setup')/1e6,
             setup_ms=median(r['setup'] for r in res)/1e6)
    for name,t in [('empty',c['empty']['first']),('installed',c['installed']['first']),
                   ('with_import',c['installed']['first']+c['installed']['import_ns']),
                   ('resident',median(r['first'] for r in res))]:
        row[name+'_ms']=t/1e6
        # In an active worker the eager baseline has also warmed up.
        calls,ms=crossover(t,eager if name=='resident' else base,new,eager)
        row[name+'_calls']=calls
        row[name+'_break_ms']=ms
    rows.append(row)
with (root/'comparison.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
def midpoint(key):
    v=[r[key] for r in rows if r[key]!=None]
    return median(v) if v else 0
def fmt(n):
    return '—' if n==None else f'{n:,.3f}'
def table(head,data):
    return '<div><table><tr>'+''.join(f'<th>{k}</th>' for k in head.split('|'))+'</tr>'+''.join(
        '<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in data)+'</table></div>'
speed=geometric_mean(r['speedup'] for r in rows)
retained=geometric_mean(r['previous_over_new'] for r in rows)
wins=sum(r['speedup']>1 for r in rows)
summary=[]
for key,title in [('empty','Empty artifact cache'),('installed','After setup'),('with_import','After setup + Titan import'),('resident','Running worker')]:
    summary.append([title,fmt(midpoint(key+'_ms')),f"{midpoint(key+'_calls'):,.0f}",fmt(midpoint(key+'_break_ms'))])
print(summary)
print('eager first',midpoint('eager_first_ms'),'previous setup',midpoint('old_setup_ms'),'setup',midpoint('setup_ms'),'previous first',midpoint('previous_first_ms'))
print('wins/speed/retention/max error',wins,speed,retained,max(r['max_error'] for r in rows))
for r in rows:print(r['batch'],r['model'],*[round(r[k],3) for k in ('eager_us','previous_us','titan_us','speedup','installed_ms')],r['installed_calls'])
html=f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Titan · Startup study</title><style>
body{{max-width:1140px;margin:auto;padding:4vw;background:#f4f7fa;color:#172f42;font:16px/1.55 system-ui}}
h1{{font-size:clamp(30px,5vw,56px);letter-spacing:-.05em;margin:.35em 0}}h2{{margin-top:2em}}
p{{max-width:82ch}}small{{color:#007061;font-weight:bold;letter-spacing:.14em}}
div{{overflow:auto;border-radius:10px}}table{{width:100%;font-size:14px;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}
td,th{{padding:10px;text-align:right;white-space:nowrap;border-bottom:1px solid #dde7ef}}th{{background:#17394b;color:white}}td:first-child,th:first-child{{text-align:left}}tr:hover{{background:#dcf4e9}}
</style><small>APPLE M5 / CPU FLOAT32 / ONE THREAD</small><h1>When does Titan pay off?</h1>
<p>Across 15 workloads, the reusable kernel achieved <b>{speed:.3f}×</b> the warm throughput of eager PyTorch and <b>{retained:.3f}×</b> that of the previous O3. It beat eager in {wins} of 15 cases. Ratios use geometric means.</p>
<h2>First result and estimated break-even</h2>
<p>Median first result for eager PyTorch was {midpoint('eager_first_ms'):.3f} ms. Each row below shows medians across workloads. Break-even columns include only cases with warm savings. The estimated elapsed time includes startup and back-to-back calls.</p>'''
html+=table('Start condition|First result ms|Calls|Time to break even ms',summary)
html+=f'''<p>Empty cache includes the hardware probe and native build. After setup loads the prebuilt artifact in a fresh process. The worker already has that library in memory. The previous O3 took {midpoint('old_setup_ms'):.2f} ms median for uncached graph setup with imports and hardware probing warm. Binding new weights in a running worker took {midpoint('setup_ms'):.3f} ms median.</p>
<h2>Warm end-to-end latency · µs</h2><p>Each row uses the median of three randomized rounds. Speedup is eager divided by new Titan. A value below 1 means eager was faster.</p>'''
html+=table('Batch|K|N|Model|Eager|Old O3|New O3|New p95|Speedup',[[*list(r.values())[:4],*[fmt(r[k]) for k in ('eager_us','previous_us','titan_us','p95_us','speedup')]] for r in rows])
html+='<h2>Per-workload startup · ms</h2><p>Calls and time estimates below use the prepared installation, excluding Titan import. A dash means no warm saving.</p>'
html+=table('Batch|K|N|Model|Eager|Empty|Installed|Worker|Calls|Break-even ms',[[*list(r.values())[:4],*[fmt(r[k]) for k in ('eager_first_ms','empty_ms','installed_ms','resident_ms')],r['installed_calls'] or '—',fmt(r['installed_break_ms'])] for r in rows])
html+=f'''<h2>Method and limits</h2><p>PyTorch {warm[0]['torch']}, one CPU thread, inference mode. Five unseen triples each run a linear layer, two-layer ReLU MLP and residual MLP. Each case uses a fixed seed and the same weights and input across methods. Measurements begin with the model and tensor ready. Python startup, PyTorch import and model construction are excluded. One new process per cold observation, seven new bindings per worker case. Each warm round uses 30 warmups and 100 shuffled timed calls.</p>
<p>For n calls the estimated total is first-call time plus (n − 1) times warm latency. Round the crossover up to a whole call. The worker compares against warm eager. These are estimates for continuous inference on this machine. Cache state, scheduling, and model construction can change deployment results. Maximum absolute error {max(r['max_error'] for r in rows):.3g}.</p>'''
(root/'report.html').write_text(html)
