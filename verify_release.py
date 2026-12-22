"""One command to verify the current checkout without rerunning training or tuning."""
from pathlib import Path
import hashlib, json, os, subprocess, sys, shutil, tempfile, math
root=Path(__file__).resolve().parent
os.chdir(root)
if not __debug__: raise SystemExit('Run without -O so assertions remain enabled')
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
py=sys.executable
def run(*cmd):
    print('+',*cmd,flush=True)
    subprocess.run(cmd,check=True)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=root/'MANIFEST.sha256'
if manifest.exists():
    for line in manifest.read_text().splitlines():
        sha,name=line.split('  ',1)
        if digest(root/name)!=sha:raise ValueError(f'Archive integrity failure in {name}')
    print('Distribution checksums passed')
run('./release/Titan/demo.command')
run(py,'-m','unittest')
run(py,'extended.py')
run(py,'large/test_dense.py')
run(py,'large/test_panels.py')
for script in ('verify','test_stream','verify_cnn','verify4'):
    subprocess.run([py,script+'.py'],cwd='standalone',check=True)
def load(path):return json.loads(Path(path).read_text())
for mode in ('linux','repeat','metal'):
    record=load('large/'+mode+'.json')
    assert record['mode']==('metal' if mode=='metal' else 'linux')
    ids=set()
    for row in record['results']:
        ids.add((row['name'],*row['mkn']))
        assert len(row['us'])==3 and len(row['max_abs'])==3
        assert all(math.isfinite(e) and 0<=e<1e-5 for e in row['max_abs'])
    assert len(ids)==12
    if mode=='linux':cases=ids
    else:assert ids==cases
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    for f in Path('large').glob('*.json'):shutil.copy(f,d)
    for name,expected in [('report.py','report.html'),('transfer_report.py','transfer.md')]:
        shutil.copy(Path('large')/name,d)
        run(py,str(d/name))
        assert digest(d/expected)==digest(Path('large')/expected)
ecg=load('validation/ecg.json')
assert ecg['split']==[17418,2183,2198] and ecg['test_patients']==1904
assert ecg['methods']['fp']['max_abs']<=1e-5
for name in ('fp','dynamic','static'):
    subprocess.run(['standalone/titan','validation/models/'+name+'.titan','--inspect'],check=True,stdout=subprocess.DEVNULL)
print('Saved Linux, M5 and ECG records checked')
import torch
from hardware.compare import Residual,nn,titan
import metal_backend
torch.set_num_threads(1)
skipped=[]
if metal_backend.bridge().devices() and torch.backends.mps.is_available():
    torch.manual_seed(124)
    for m in (41,449):
        for model in (Residual(385,401),nn.Sequential(nn.Linear(385,401),nn.ReLU())):
            model.eval()
            x=torch.randn(m,385)
            prog=titan.compile(model,(x,),target='metal',opt_level=2)
            assert isinstance(prog,metal_backend.DenseMetal if m>=448 else metal_backend.Metal)
            with torch.inference_mode():
                for _ in range(3):
                    x=torch.randn_like(x)
                    torch.testing.assert_close(prog(x),model(x),atol=1e-5,rtol=1e-4)
    print('Live Metal dispatch passed')
else:skipped.append('live Metal (no visible MPS device)')
if shutil.which('docker') and subprocess.run(['docker','--context','desktop-linux','image','inspect','titan-local-benchmark:arm64'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
    run('bash','large/linux.sh','test_panels.py')
else:skipped.append('live Linux (Docker Desktop or cached image unavailable)')
if Path('validation/data/archive.zip').exists() and all((Path('validation/data')/p.name).exists() for p in Path('validation/models').iterdir()):
    for f in Path('validation/models').iterdir():
        assert digest(f)==digest(Path('validation/data')/f.name),f
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)/'ecg.json'
        run(py,'validation/ecg.py','--evaluate','--output',str(dest))
        assert load(dest)==ecg
    print('Full PTB-XL replay matched')
else:skipped.append('PTB-XL replay (local source data or matching checkpoints unavailable)')
for s in skipped:print('SKIP',s)
if skipped and '--strict' in sys.argv:raise SystemExit('Strict verification requires all live checks')
print('PASS completed checks. Skips:',len(skipped))
