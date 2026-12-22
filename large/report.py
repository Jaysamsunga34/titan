from pathlib import Path
import json,statistics as s,math
root=Path(__file__).resolve().parent
def read(name):
    d=json.loads((root/(name+'.json')).read_text())
    assert len(d['results'])==12
    for r in d['results']:
        for samples in r['us']+(r['device'] if d['mode']=='metal' else []):
            assert len(samples)==60 and all(math.isfinite(v) and v>0 for v in samples)
        a,b,c=map(s.median,r['us'])
        assert a/b==r['vs_old'] and c/b==r['vs_torch']
    return d
html="""<!DOCTYPE html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Titan | Large batches</title><style>body{font:16px/1.6 system-ui;max-width:980px;color:#142b40;margin:4% auto;padding:0 3%}h2{color:#006761}div{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #d2dce0;padding:8px}td:first-child,th:first-child{text-align:left}p{max-width:80ch}.win{color:#006761;font-weight:bold}</style>TITAN · FP32 INFERENCE<h1>Large-batch results</h1>
<p>Median wall time in microseconds for linear + ReLU and two-layer residual networks. Ratios above one favor optimized Titan. Near ties can change with system load.</p>"""
for mode,title in [('linux','Linux ARM64 · Docker Desktop VM'),('metal','M5 · Metal and PyTorch MPS')]:
    if not (root/(mode+'.json')).exists():
        html+='<h2>'+title+'</h2>New GPU measurements unavailable.'
        continue
    runs=[read(mode)]
    if mode=='linux':runs.append(read('repeat'))
    html+='<h2>'+title+'</h2>'
    for i,d in enumerate(runs):
        rows=d['results']
        text=f"Run {i+1} · PyTorch {d['torch']} · {sum(r['vs_torch']>1 for r in rows)}/12 lower medians · geometric mean {s.geometric_mean(r['vs_torch'] for r in rows):.3f}× vs PyTorch and {s.geometric_mean(r['vs_old'] for r in rows):.3f}× vs previous Titan · max optimized absolute error {max(r['max_abs'][1] for r in rows):.3g}"
        print(mode,text)
        html+=f'<p>{text}</p>'
    html+='<div><table><tr><th>Model<th>Batch × input × hidden<th>Old<th>New<th>PyTorch<th>vs old<th>vs PyTorch'
    if len(runs)>1:html+='<th>Repeat vs PyTorch'
    for idx,r in enumerate(runs[0]['results']):
        html+=f"<tr><td>{r['name']}<td>"+' × '.join(map(str,r['mkn']))+''.join(f'<td>{s.median(t):.1f}' for t in r['us'])+f"<td>{r['vs_old']:.2f}×"
        for d in runs:
            v=d['results'][idx]
            assert (v['name'],v['mkn'])==(r['name'],r['mkn'])
            html+=f"""<td class="{'win' if v['vs_torch']>1 else ''}">{v['vs_torch']:.3f}×"""
    html+='</table></div>'
html+="""<h2>What changed</h2><p>Linux uses 6 × 16 register blocks, contiguous weight panels, four-way reduction unrolling, row blocking and fused multiply-add. The GPU candidate uses Apple MPS matrix multiplication with custom bias plus activation or residual kernels. Both keep static weights across calls.</p>
<h2>Protocol</h2><p>Single-threaded CPU runs. Twelve warmups followed by 60 measured calls per implementation, balanced across all six execution orders. Nine inputs per shape, seed 73012. Outputs checked during warmup and the final nine calls against PyTorch CPU at absolute tolerance 1e−5 and relative tolerance 1e−4. Compilation and packing excluded. GPU starts and ends with CPU tensors. No bare-metal Linux measurements.</p>"""
(root/'report.html').write_text(html)
