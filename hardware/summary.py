from pathlib import Path
import json,sys,statistics
root=Path(__file__).resolve().parent
lines=['# Titan paired inference','', 'Median wall time in microseconds, with input and output on CPU. Speedup is PyTorch time divided by Titan time. Each result uses 100 paired calls after 10 warmups.']
for mode in sys.argv[1:]:
    d=json.loads((root/(mode+'.json')).read_text())
    assert d['mode']==mode.split('-')[0] and len(d['results'])==6
    lines.extend(['','## '+d.get('environment',mode), '', f"{d['platform']} · PyTorch {d['torch']}",'','| Model | Batch × input × hidden | Titan | PyTorch | Speedup | Max abs. error vs CPU |','|---|---|---:|---:|---:|---:|'])
    for r in d['results']:
        a,b=r['titan_us'],r['pytorch_us']
        assert len(a)==len(b)==100 and min(a+b)>0
        t,p=map(statistics.median,(a,b))
        shape=' × '.join(map(str,r['mkn']))
        lines.append(f"| {r['model']} | {shape} | {t:.2f} | {p:.2f} | {p/t:.3f}× | {max(r['max_error']):.3g} |")
print('\n'.join(lines))
