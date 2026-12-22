import json,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[1]
methods=json.loads((root/'validation/ecg.json').read_text())['methods']
html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Titan research results</title>
<style>body{margin:5% auto;padding:0 4%;max-width:860px;font:17px/1.55 system-ui;color:#182e41}h2,a{color:#006b67}table{width:100%;font-size:90%;font-variant-numeric:tabular-nums;border-collapse:collapse}th,td{padding:8px;text-align:right;border-bottom:1px solid #ccdada}td:first-child,th:first-child{text-align:left}div{overflow:auto}p{max-width:74ch}</style>
TITAN &nbsp; / &nbsp; RESEARCH RESULTS &nbsp; · &nbsp; 21 DEC 2026
<h1>ECG inference on Apple M5 CPU</h1>
<p>FP32 reproduced PyTorch’s macro AUROC on 2,198 held-out recordings from 1,904 patients. Static INT8 changed 83 of 10,990 binary decisions at a zero-logit threshold. Similar ranking performance can hide individual prediction changes.</p>
<div><table><tr><th>Engine<th>Macro AUROC<th>95% interval<th>Max logit error<th>Changes"""
for name,m in zip(['PyTorch','Titan FP32','Dynamic INT8','Static INT8'],methods.values()):
    lo,hi=m['macro_ci']
    html+=f"<tr><td>{name}<td>{m['macro']:.6f}<td>{lo:.5f}–{hi:.5f}<td>{m['max_abs']:.5g}<td>{m['changed_at_zero']}"
html+='</table></div><h3>AUROC by diagnostic superclass</h3><div><table><tr><th>Engine<th>NORM<th>MI<th>STTC<th>CD<th>HYP'
for name,m in methods.items():
    html+='<tr><td>'+name+''.join(f'<td>{a:.5f}' for a in m['auc'])
html+="""</table></div>
<p>We used 17,418 recordings for training, 2,183 for validation and 2,198 for testing in patient-disjoint folds 1–8, 9 and 10. The CNN used 12 leads at 100 Hz, centered per lead in mV. Diagnostic SCP code presence defined multilabel targets regardless of likelihood. We selected epoch 10 by validation macro AUROC and calibrated static INT8 on 256 training recordings.</p>
<p>Paired resampling of test patients (1,000 draws, seed 417) gave a 95% interval of −0.00073 to +0.00022 for static INT8 minus PyTorch macro AUROC. Intervals exclude training variability. This internal evaluation does not establish clinical safety or external generalization.</p>
<p>Wagner et al., <a href="https://physionet.org/content/ptb-xl/1.0.3/">PTB-XL v1.0.3</a>, PhysioNet (2022), CC BY 4.0.</p>
<h2>Emulated Linux · i686</h2>
<p>Alpine Linux 6.12.115 under v86 ran Linear + ReLU at two Titan optimization levels. All six outputs passed comparison against PyTorch tensors generated on macOS. Guest timings include emulator effects and cannot predict native Linux performance.</p>
<div><table><tr><th>Batch × input × output<th>Level<th>Median µs/call<th>Max error"""
rows=0
for line in (root/'linux/recheck.log').read_text().splitlines():
    if line.startswith('TITAN ') and 'ns_per_call' in line:
        f=line.split()
        rows+=1
        html+=f"<tr><td>{' × '.join(f[1:4])}<td>{f[4]}<td>{statistics.median(map(int,f[8:]))/1000:.2f}<td>{f[6]}"
assert rows==6
html+="""</table></div><p>Each median covers 11 groups of 20 calls after 600 warmups. O2 uses width-16 packing. The guest runs kernels only.</p>
<h2>Later hardware study</h2>
<p>The follow-up M5 GPU and ARM64 Linux measurements are in <a href="large/report.html">the large-batch report</a>. The x86 measurements above refer only to the earlier emulation study.</p>"""
(root/'study.html').write_text(html)
