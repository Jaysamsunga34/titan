from pathlib import Path
import csv,json,math
from statistics import median,geometric_mean as gm
d=Path(__file__).parent/'v3'
data=list(map(json.loads,(d/'samples.jsonl').read_text().splitlines()))
assert len(data)==18
rows=[]
for name in dict.fromkeys(r['name'] for r in data):
    group=[r for r in data if r['name']==name]
    assert len(group)==3
    r=group[0]
    row=dict(name=name,input='×'.join(map(str,r['shape'])),model=r['model'])
    for m in ('torch','fp','int8'):
        row[m+'_first_ms']=median(a[m+'_first'] for a in group)/1e6
        for key in ('ns','trips'):
            assert all(len(a[key][m])==100 for a in group)
            row[m+'_'+key+'_us']=median(median(a[key][m]) for a in group)/1000
            row[m+'_'+key+'_p95_us']=median(sorted(a[key][m])[94] for a in group)/1000
        row[m+'_bytes']=r[m+'_bytes']
        row[m+'_max']=max(a[m+'_max'] for a in group)
        row[m+'_nrmse']=math.sqrt(sum(a[m+'_sq'] for a in group)/sum(a['energy'] for a in group))
    row['fp_gain']=row['torch_ns_us']/row['fp_ns_us']
    row['int8_gain']=row['torch_ns_us']/row['int8_ns_us']
    row['size_ratio']=row['fp_bytes']/row['int8_bytes']
    rows.append(row)
with (d/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def gain(a,b,key='ns'):
    return gm(r[a+'_'+key+'_us']/r[b+'_'+key+'_us'] for r in rows)
count=sum(r['count'] for r in data)
print(count,gain('torch','fp'),gain('torch','int8'),gain('int8','fp'),gain('torch','int8','trips'),gm(r['size_ratio'] for r in rows))
for r in rows:print(r['name'],*[round(r[k],2) for k in ('torch_ns_us','fp_ns_us','int8_ns_us','size_ratio')],r['fp_max'],r['int8_nrmse'],r['int8_max'])
def table(header,body):
    return '<div><table><tr>'+''.join(f'<th>{h}</th>' for h in header.split('|'))+'</tr>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in body)+'</table></div>'
html=f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Titan · INT8 CNNs</title><style>
body{{font:16px/1.6 system-ui;color:#15374b;max-width:1120px;margin:4vw auto;padding:0 4vw;background:#f4f7f9}}h1{{font-size:clamp(32px,5vw,58px);letter-spacing:-.05em;margin:.3em 0}}small{{color:#00705e;font-weight:bold;letter-spacing:.14em}}p{{max-width:82ch}}div{{overflow:auto}}table{{background:white;width:100%;font-size:14px;border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{text-align:right;border-bottom:1px solid #dbe7ec;padding:9px;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}th{{background:#17394c;color:white}}</style>
<small>TITAN / M5 / SINGLE THREAD</small><h1>INT8 versus FP32</h1>
<p>Across six unseen CNNs, Titan FP32 achieved {gain('torch','fp'):.2f}× the throughput of eager PyTorch. Titan INT8 achieved {gain('torch','int8'):.2f}×. INT8 elapsed time was {gain('int8','fp'):.2f}× Titan FP32, including dynamic quantization, packing and rescaling. The FP32-to-INT8 model file size ratio was {gm(r['size_ratio'] for r in rows):.2f}×. All ratios are geometric means.</p>'''
for key,title in [('ns','Worker compute'),('trips','Full request including pipes')]:
    html+=f'<h2>{title} · µs</h2>'+table('Network|Input|PyTorch|Titan FP32|Titan INT8|Torch / INT8|FP32 / INT8',[[r['name'],r['input'],*[round(r[m+'_'+key+'_us'],2) for m in ('torch','fp','int8')],*[round(r[m+'_'+key+'_us']/r['int8_'+key+'_us'],2) for m in ('torch','fp')]] for r in rows])
html+='<h2>Accuracy and storage</h2>'+table('Network|FP32 max error|INT8 max error|INT8 relative RMS|FP32 bytes|INT8 bytes',[[r['name'],f"{r['fp_max']:.3g}",f"{r['int8_max']:.3g}",f"{r['int8_nrmse']:.3%}",r['fp_bytes'],r['int8_bytes']] for r in rows])
html+=f'''<p>{count:,} output values per implementation. FP32 passed absolute tolerance 1e-5 and relative tolerance 1e-4. Relative RMS is the Euclidean norm of output error divided by that of eager FP32 outputs across all seeds. Models have random parameters. This measures numerical fidelity, not trained classification accuracy.</p>
<h2>Protocol</h2><p>Each sequential network has three convolutions, two eval batch normalizations folded at export, two ReLUs, max and average pooling. The point variants use 1×1 kernels. SMOPA multiplies signed INT8 weights and activations with INT32 accumulation. Output scaling, bias, activation and pooling use FP32. Three seeds per network, four changing inputs per seed. Persistent workers received 20 warmups then 100 shuffled measured requests. Each cell is the median of three round medians. Titan reuses allocated buffers and PyTorch uses normal eager allocation. See comparison.csv for layer details, first response and p95.</p>'''
(d/'report.html').write_text(html)
