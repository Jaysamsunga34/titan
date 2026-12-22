from pathlib import Path
import csv,json,math
from statistics import median,geometric_mean as gm
d=Path(__file__).parent/'v4'
data=list(map(json.loads,(d/'samples.jsonl').read_text().splitlines()))
assert len(data)==24
rows=[]
for name in dict.fromkeys(r['name'] for r in data):
    group=[r for r in data if r['name']==name]
    assert len(group)==3
    r=group[0]
    row=dict(name=name,input='×'.join(map(str,r['shape'])),model=r['model'])
    for m in ('torch','fp','dynamic','static'):
        row[m+'_first_ms']=median(a[m+'_first'] for a in group)/1e6
        for key in ('ns','trips'):
            assert all(len(a[key][m])==100 for a in group)
            row[m+'_'+key+'_us']=median(median(a[key][m]) for a in group)/1000
            row[m+'_'+key+'_p95_us']=median(sorted(a[key][m])[94] for a in group)/1000
        row[m+'_bytes']=r[m+'_bytes']
        row[m+'_max']=max(a[m+'_max'] for a in group)
        row[m+'_nrmse']=math.sqrt(sum(a[m+'_sq'] for a in group)/sum(a['energy'] for a in group))
    row['fp_gain']=row['torch_ns_us']/row['fp_ns_us']
    row['static_gain']=row['torch_ns_us']/row['static_ns_us']
    row['size_ratio']=row['fp_bytes']/row['static_bytes']
    rows.append(row)
with (d/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def gain(a,b,key='ns'):
    return gm(r[a+'_'+key+'_us']/r[b+'_'+key+'_us'] for r in rows)
count=sum(r['count'] for r in data)
print(count,gain('torch','static'),gain('fp','static'),gain('dynamic','static'),gain('fp','static','trips'),gm(r['size_ratio'] for r in rows))
print(max(r['fp_max'] for r in rows))
def table(header,body):
    return '<div><table><tr>'+''.join(f'<th>{h}</th>' for h in header.split('|'))+'</tr>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in body)+'</table></div>'
digits=json.loads((d/'digits.json').read_text())
prof=json.loads((d/'profile.json').read_text())
methods=['torch','fp','dynamic','static']
html="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Titan · Static INT8</title><style>
body{font:16px/1.6 system-ui;color:#183244;max-width:1120px;margin:4vw auto;padding:0 4vw;background:#f4f7f9}h1{font-size:clamp(32px,5vw,58px);letter-spacing:-.05em;margin:.3em 0}small{color:#00705e;font-weight:bold;letter-spacing:.14em}p{max-width:84ch}div{overflow:auto}table{background:white;width:100%;font-size:14px;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #dbe7ec;padding:9px;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#17394c;color:white}tr:hover{background:#dbf5ec}</style>
<small>TITAN / APPLE M5 / ONE CPU THREAD</small><h1>Static INT8 inference</h1>"""
html+=f"""<p>Static INT8 beat Titan FP32 on {sum(r['static_ns_us']<r['fp_ns_us'] for r in rows)} of eight fresh CNNs. Geometric mean compute speedups were {gain('fp','static'):.2f}× over FP32, {gain('dynamic','static'):.2f}× over dynamic INT8 and {gain('torch','static'):.2f}× over eager PyTorch. A ratio below 1 marks a slowdown.</p>"""
for key,label in [('ns','Worker compute'),('trips','Round trip including pipes')]:
    html+=f'<h2>{label} · µs</h2>'+table('Network|Input|Eager|FP32|Dynamic INT8|Static INT8|FP32 / static',[[r['name'],r['input'],*[round(r[m+'_'+key+'_us'],2) for m in methods],round(r['fp_'+key+'_us']/r['static_'+key+'_us'],3)] for r in rows])
html+='<h2>Accuracy against eager FP32</h2>'+table('Network|FP32 max error|Dynamic relative RMS|Static relative RMS|Static max error|FP32 / static bytes',[[r['name'],f"{r['fp_max']:.2g}",*[f"{r[m+'_nrmse']:.2%}" for m in methods[2:]],round(r['static_max'],5),round(r['size_ratio'],2)] for r in rows])
html+=f'<p>Relative RMS is the norm of prediction errors divided by the reference norm across all seeds. Each method was compared on {count:,} output values. Static quantization can clip activations beyond the calibration range. Grid-point was slower than FP32.</p>'
html+='<h2>Trained residual classifier · handwritten digits</h2>'+table('Method|Correct|Accuracy|Changed labels vs eager|Logit relative RMS',[[m,r['correct'],f"{r['correct']/r['total']:.2%}",r['changes'],f"{r['nrmse']:.3%}"] for m,r in digits.items()])
html+='<p>One seeded random split of scikit-learn digits, with 1,309 training, 128 calibration and 360 test images. The 16-epoch model uses two identity residual blocks, global average pooling and a linear head. The split is not writer-separated. This small experiment does not guarantee accuracy on other models.</p>'
html+='<h2>Original dynamic INT8 profile · µs</h2>'+table('Development case|Patches|Scale + pack|Dot + output|Pool',[[key,*[round(x,2) for x in values.values()]] for key,values in prof.items()])
html+='<p>Instrumented mean across 241 calls on earlier development cases. Final measurements used a separate set of networks and no stage timers. Static INT8 changes calibration, packing, pooling and intermediate storage together. The experiment does not isolate the speedup from each change.</p><h2>Protocol</h2><p>Each fresh workload used three independent weight seeds with 16 separate calibration examples and four changing evaluation inputs per seed. Four persistent workers, 20 warmups and 100 shuffled measured requests each. Cells show medians of three run medians. Timing excludes export and calibration. Pipe measurements include host serialization and scheduling. See comparison.csv for first response, p95 and exact layer descriptions.</p>'
(d/'report.html').write_text(html)
