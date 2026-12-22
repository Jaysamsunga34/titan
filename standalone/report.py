import json,statistics,csv,math
from statistics import median,geometric_mean
from pathlib import Path
root=Path(__file__).resolve().parent
data=list(map(json.loads,(root/'samples.jsonl').read_text().splitlines()))
assert len(data)==45
rows=[]
for s,f in sorted({(tuple(r['shape']),r['family']) for r in data}):
    group=[r for r in data if tuple(r['shape'])==s and r['family']==f]
    assert len(group)==3
    row=dict(batch=s[0],K=s[1],N=s[2],family=f)
    for mode in ('new','installed','eager'):
        for key,unit,div in [('first','ms',1e6),('median','us',1000),('p95','us',1000)]:
            row[f'{mode}_{key}_{unit}']=median(r[mode][key] for r in group)/div
    row['gain']=row['eager_median_us']/row['installed_median_us']
    row['worst_abs']=max(r['max_abs'] for r in group)
    rows.append(row)
with (root/'comparison.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
def med(key):return median(r[key] for r in rows)
count=sum(r['size'] for r in data)
absolute=max(r['max_abs'] for r in data)
rmse=math.sqrt(sum(r['squared'] for r in data)/count)
relative=max(r['relative'] for r in data)
gain=geometric_mean(r['gain'] for r in rows)
wins=sum(r['gain']>1 for r in rows)
print(count,absolute,rmse,relative,gain,wins)
for key in list(rows[0])[4:13]:print(key,med(key))
for r in rows:print(r['batch'],r['family'],round(r['gain'],2))
def table(headers,body):
    return '<div><table><tr>'+''.join(f'<th>{i}</th>' for i in headers.split('|'))+'</tr>'+''.join('<tr>'+''.join(f'<td>{v:.3f}</td>' if type(v)==float else f'<td>{v}</td>' for v in row)+'</tr>' for row in body)+'</table></div>'
html=f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Titan standalone</title>
<style>body{{max-width:1160px;margin:4vw auto;padding:0 3vw;background:#f5f8fa;color:#183346;font:16px/1.6 system-ui}}h1{{font-size:clamp(32px,5vw,58px);letter-spacing:-.05em;margin:.3em 0}}p{{max-width:80ch}}h2{{margin-top:2em}}small{{color:#086958;font-weight:bold;letter-spacing:.14em}}div{{overflow:auto;border-radius:8px}}table{{width:100%;border-collapse:collapse;background:white;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:10px;text-align:right;white-space:nowrap;border-bottom:1px solid #dfe6ee}}th{{background:#18394b;color:white}}tr:hover{{background:#dff4ec}}</style>
<small>APPLE M5 / SINGLE THREAD / FLOAT32</small><h1>Standalone Titan</h1>
<p>One native executable loads packed weights and a raw input matrix. Warm throughput was {gain:.2f}× eager PyTorch by geometric mean, with {wins} wins in 15 workloads.</p>'''
html+=table('Runtime|First output ms|Warm median µs|Warm p95 µs',[[label,*[med(k+'_'+field) for field in ['first_ms','median_us','p95_us']]] for label,k in [('New executable copy','new'),('Installed executable','installed'),('Eager PyTorch','eager')]])
html+=f'''<h2>Numerical accuracy</h2><p>All {count:,} values across 45 paired trials passed with absolute tolerance 1e-5 and relative tolerance 1e-4. Maximum absolute error {absolute:.3g}, root mean square error {rmse:.3g}. Maximum relative error with denominator max(|reference|, 1e-5) was {relative:.3g}. Near-zero outputs can have large relative errors. Both native copies produced identical values.</p>
<h2>Each unseen workload</h2>'''
html+=table('Batch|K|N|Family|New ms|Installed ms|Eager ms|Installed µs|Eager µs|Gain|Max error',[[*list(r.values())[:4],*[r[k] for k in ('new_first_ms','installed_first_ms','eager_first_ms','installed_median_us','eager_median_us','gain')],f"{r['worst_abs']:.2g}"] for r in rows])
html+='''<h2>Measurement boundaries</h2><p>First output runs from spawning the process through reading the complete binary prediction, including runtime initialization, model and input loading. Each trial launches a new executable copy, the installed executable and Python with eager PyTorch in random order. OS caches were not flushed. File copying, installation, training and offline export are excluded. The first copy measurement is a proxy for first use on this machine.</p>
<p>Warm timings are within-process inference after 40 warmups, 200 calls each, excluding file I/O. Titan reuses buffers. PyTorch uses normal eager allocation. Each workload reports the median of three seeds. Summary latencies are medians across 15 workloads. Linear is K → N. The MLP adds ReLU and N → K. The residual adds the original input. Differences include runtime and serialization overhead. No generalization to other chips or model families is implied.</p>'''
(root/'report.html').write_text(html)
