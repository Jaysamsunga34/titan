"""Build a distribution without local environments, patient records or caches."""
import hashlib,zipfile,subprocess,tempfile,os
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
Path('build').mkdir(exist_ok=True)
out=Path('build/Titan-complete.zip')
folders='docs results research performance startup deployment standalone extras release validation linux metal hardware large'.split()
files=[Path('verify.command'),Path('Makefile'),Path('.gitignore'),*Path('.').glob('*.py'),*Path('.').glob('*.md'),Path('study.html')]
for folder in folders:
    for base,dirs,names in os.walk(folder):
        dirs[:]=[d for d in dirs if d not in {'build','__pycache__','winners','old-winners','.venv','.git'} and str(Path(base)/d)!='validation/data']
        for name in names:
            p=Path(base)/name
            if p.is_symlink() or name.startswith('.') or p.suffix in ('.tmp','.pyc') or name in ('remote.log','session.log','attempt.log'):continue
            files.append(p)
assert not any('validation/data' in str(f) for f in files)
with tempfile.TemporaryDirectory(dir='build') as tmp:
    temp=Path(tmp)/out.name
    lines=[]
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            z.write(f,'Titan/'+str(f))
            lines.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f}\n')
        z.writestr('Titan/MANIFEST.sha256',''.join(lines))
    subprocess.run(['unzip','-q',temp,'-d',tmp],check=True)
    stage=Path(tmp)/'Titan'
    subprocess.run(['shasum','-a','256','-c','MANIFEST.sha256'],cwd=stage,check=True,stdout=subprocess.DEVNULL)
    subprocess.run(['./release/Titan/demo.command'],cwd=stage,check=True)
    os.replace(temp,out)
print(out,len(files),'files verified')
