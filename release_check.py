"""Assemble a self-contained native release and verify it in isolation."""
from pathlib import Path
import hashlib,os,subprocess,tempfile,zipfile,shutil,json
root=Path(__file__).resolve().parent
dist=root/'release'
native=root/'standalone'
def call(*args,cwd):
    return subprocess.check_output(args,cwd=cwd,env={'PATH':'/nonexistent'})
with tempfile.TemporaryDirectory() as tmp:
    stage=Path(tmp)/'Titan'
    stage.mkdir()
    for f in [native/'titan',native/'v4/digits.f32',native/'v4/report.html',*[dist/n for n in ('demo.command','digits.titan','wave.f32','wave.titan','selection.json','wave.json','README.md')]]:
        shutil.copy2(f,stage/f.name)
    def verify(path):
        assert b'PASS' in call('./demo.command',cwd=path)
        assert len(call('./titan','wave.titan','wave.f32',cwd=path))==8*5*4
        assert b'static INT8' in call('./titan','digits.titan','--inspect',cwd=path)
        assert call('./titan','--version',cwd=path).startswith(b'Titan 1.')
    verify(stage)
    (stage/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in sorted(stage.iterdir())))
    archive=Path(tmp)/'Titan-M5.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in stage.iterdir(): z.write(f,'Titan/'+f.name)
    subprocess.run(['unzip','-q',archive,'-d',Path(tmp)/'check'],check=True)
    verify(Path(tmp)/'check/Titan')
    shutil.copy2(archive,dist/archive.name)
print('Native release verified before and after extraction')
