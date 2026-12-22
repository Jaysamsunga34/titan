"""Check saved samples and render a standalone comparison."""
import json, math, statistics as stats
from html import escape
from pathlib import Path
root=Path(__file__).parent
html="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Titan vs PyTorch</title>
<style>body{font:16px/1.55 system-ui;color:#162e43;max-width:960px;margin:4% auto;padding:0 4%}h2{margin-top:2em;color:#07685e}div{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:9px;text-align:right;border-bottom:1px solid #dae4e9}td:first-child,th:first-child{text-align:left}.win{color:#086f56}.loss{color:#9e4114}small{letter-spacing:2px}p{max-width:80ch}</style>
<small>TITAN / HARDWARE STUDY</small><h1>Titan O2 vs PyTorch eager</h1>
<p>Warm FP32 inference, median microseconds per call. A ratio above 1 means Titan was faster. Each row compares the same model and inputs on the same platform. The dimensions are batch, input width and linear output or residual hidden width.</p>"""
keys=[]
for mode,title in [('metal','Apple M5 GPU · Metal vs MPS'),('linux-vm','ARM64 Linux CPU · Docker Desktop VM')]:
    d=json.loads((root/(mode+'.json')).read_text())
    assert len(d['results'])==6 and d['threads']==1
    assert d['mode']==mode.split('-')[0]
    group=[]
    wins=0
    rows=''
    for r in d['results']:
        group.append((r['model'],r['mkn']))
        a,b=r['titan_us'],r['pytorch_us']
        for v in [a,b]+([r['metal_device_us']] if mode=='metal' else []):
            assert len(v)==100 and all(math.isfinite(x) and x>0 for x in v)
        t,p=stats.median(a),stats.median(b)
        assert (t,p,p/t)==(r['titan_median_us'],r['pytorch_median_us'],r['titan_speedup'])
        wins+=int(t<p)
        shape=' × '.join(map(str,r['mkn']))
        err=max(r['max_error'])
        assert math.isfinite(err)
        rows+=f"<tr><td>{r['model']}<td>{shape}<td>{t:.2f}<td>{p:.2f}<td class={'win' if t<p else 'loss'}>{p/t:.3f}×<td>{err:.3g}"
    assert not keys or keys==group
    keys=group
    html+=f"<h2>{title}</h2><p>Titan was faster in {wins} of 6 cases. PyTorch {escape(d['torch'])} · {escape(d['platform'])}</p><div><table><tr><th>Model<th>Dimensions<th>Titan µs<th>PyTorch µs<th>Ratio<th>Max error{rows}</table></div>"
html+="""<h2>How to read the results</h2>
<p>Each implementation ran 10 warmups and 100 timed calls per case. The runner alternated execution order and cycled through ten inputs generated with seed 5164. Compilation and weight uploads were excluded. GPU measurements include CPU input, output transfer and completion. Device-only Titan timings are in the raw JSON.</p>
<p>Maximum absolute error covers both implementations compared with PyTorch CPU. Each output passed elementwise checks at absolute tolerance 1e−5 and relative tolerance 1e−4. Linux used one PyTorch thread and native ARM64 instructions in a virtual machine. The remote host timed out. These results do not measure bare-metal Linux or GPU-resident pipelines.</p>"""
(root/'report.html').write_text(html)
