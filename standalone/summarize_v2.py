from pathlib import Path
import csv,json,math
from statistics import median,geometric_mean
d=Path(__file__).parent/'v2'
data=list(map(json.loads,(d/'samples.jsonl').read_text().splitlines()))
assert len(data)==24
rows=[]
for name in dict.fromkeys(r['name'] for r in data):
    group=[r for r in data if r['name']==name]
    assert len(group)==3
    r=group[0]
    row=dict(name=name,input='×'.join(map(str,r['shape'])),model=r['model'])
    for m in ('torch','fp','w8'):
        row[m+'_first_ms']=median(a[m+'_first'] for a in group)/1e6
        for key in ('ns','trips'):
            row[m+'_'+key+'_us']=median(median(a[key][m]) for a in group)/1000
            row[m+'_'+key+'_p95_us']=median(sorted(a[key][m])[94] for a in group)/1000
        row[m+'_bytes']=r[m+'_bytes']
        row[m+'_max']=max(a[m+'_max'] for a in group)
        row[m+'_nrmse']=math.sqrt(sum(a[m+'_sq'] for a in group)/sum(a['energy'] for a in group))
    row['gain']=row['torch_ns_us']/row['fp_ns_us']
    row['ratio']=row['fp_bytes']/row['w8_bytes']
    rows.append(row)
with (d/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def summary(group,m,key):
    return geometric_mean(r['torch_'+key+'_us']/r[m+'_'+key+'_us'] for r in group)
for group in (rows[:6],rows):
    print('group',len(group),[(m,key,summary(group,m,key)) for m in ('fp','w8') for key in ('ns','trips')])
for r in rows:print(r['name'],*[round(r[k],3) for k in ('torch_ns_us','fp_ns_us','w8_ns_us','gain','ratio')],r['fp_max'],r['w8_nrmse'])
print(sum(r['count'] for r in data),[median(r[m+'_first_ms'] for r in rows) for m in ('torch','fp','w8')])
def table(header,body):
    return '<div><table><tr>'+''.join(f'<th>{h}</th>' for h in header.split('|'))+'</tr>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in body)+'</table></div>'
html=f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Titan · Persistent CPU inference</title><style>
body{{font:16px/1.6 system-ui;color:#15374b;max-width:1120px;margin:4vw auto;padding:0 4vw;background:#f4f7f9}}h1{{font-size:clamp(32px,5vw,56px);letter-spacing:-.05em;margin:.3em 0}}small{{color:#00705e;font-weight:bold;letter-spacing:.14em}}p{{max-width:82ch}}div{{overflow:auto}}table{{background:white;width:100%;font-size:14px;border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{text-align:right;border-bottom:1px solid #dbe7ec;padding:9px;white-space:nowrap}}th{{background:#17394c;color:white}}td:first-child,th:first-child{{text-align:left}}</style>
<small>TITAN / APPLE M5 / SINGLE THREAD</small><h1>Persistent inference</h1>
<p>Across six convolution workloads, Titan FP32 achieved {summary(rows[:6],'fp','ns'):.2f}× eager PyTorch throughput inside the worker and {summary(rows[:6],'fp','trips'):.2f}× including the pipe round trip. Ratios are geometric means. Below 1 means slower. W8 stores signed 8-bit weights per output channel and expands them once at load. Both paths compute in FP32.</p>'''
for key,title in [('ns','Worker compute'),('trips','Full request including pipes')]:
    html+=f'<h2>{title} · µs</h2>'+table('Workload|Input|PyTorch|FP32|W8|FP32 gain',[[r['name'],r['input'],*[round(r[m+'_'+key+'_us'],2) for m in ('torch','fp','w8')],round(summary([r],'fp',key),2)] for r in rows])
html+='<h2>Accuracy and model storage</h2>'+table('Workload|FP32 max error|W8 max error|W8 relative RMS|FP32 bytes|W8 bytes|Size ratio',[[r['name'],f"{r['fp_max']:.3g}",f"{r['w8_max']:.3g}",f"{r['w8_nrmse']:.3%}",r['fp_bytes'],r['w8_bytes'],round(r['ratio'],2)] for r in rows])
html+='<h2>Launch through first response · ms</h2>'+table('Workload|PyTorch|FP32|W8',[[r['name'],*[round(r[m+'_first_ms'],2) for m in ('torch','fp','w8')]] for r in rows])
html+='''<p>Three seeds per workload, four distinct inputs per seed. Each worker handled 20 warmups and 100 shuffled measured requests after first output. Cells report median round medians. Each method used the same binary pipe protocol. PyTorch returns a newly allocated tensor while Titan reuses memory. Round trips include host scheduling, serialization and transfer. Startup includes loading, initialization and first output. Offline model export is excluded.</p>
<p>All FP32 checks used absolute tolerance 1e-5 and relative tolerance 1e-4. W8 relative RMS is the square root of summed squared error divided by summed squared reference values. Random model output fidelity does not establish accuracy on a trained task. See comparison.csv for layer descriptions and p95.</p>'''
(d/'report.html').write_text(html)
