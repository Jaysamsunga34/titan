"""Build a distribution without local environments, patient records or caches."""
import hashlib,zipfile,subprocess,tempfile,os
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
Path('build').mkdir(exist_ok=True)
out=Path('build/Titan-complete.zip')
folders='web docs results research performance startup deployment standalone extras release validation linux metal hardware large'.split()
files=[Path('verify.command'),Path('Makefile'),Path('.gitignore'),*Path('.').glob('*.py'),*Path('.').glob('*.md'),Path('study.html'),Path('index.html')]
# Match the public release inventory even in a checkout without .git.
def publishable(p):
    if p.is_symlink() or p.suffix in {'.tmp','.pyc','.zip','.pem','.key'}:
        return False
    if p.suffix=='.log':
        return str(p) in {'linux/recheck.log','large/profile.log','large/cache.log','large/unroll.log'}
    return p.name=='.gitignore' or not p.name.startswith('.')

for folder in folders:
    for base,dirs,names in os.walk(folder):
        dirs[:]=[d for d in dirs if not d.startswith('.') and not (Path(base)/d).is_symlink() and d not in {'build','__pycache__','winners','old-winners','.venv','.git'} and str(Path(base)/d)!='validation/data']
        for name in names:
            p=Path(base)/name
            if p.is_symlink() or name.startswith('.') or p.suffix in ('.tmp','.pyc') or name in ('remote.log','session.log','attempt.log'):continue
            files.append(p)
files=[f for f in files if publishable(f)]
if Path('.git').exists():
    tracked=set(subprocess.check_output(['git','ls-files','-z']).decode().split(chr(0)))
    # Explicitly include the reviewed dashboard sources and tests.
    tracked.update({'index.html','dashboard.py','web/template.html','web/test.cjs','test_audit.py','docs/AUDIT.md'})
    files=[f for f in files if str(f) in tracked]
elif Path('MANIFEST.sha256').exists():
    allowed={line.split('  ',1)[1] for line in Path('MANIFEST.sha256').read_text().splitlines()}
    files=[f for f in files if str(f) in allowed]
else:
    raise RuntimeError('Release assembly requires a Git checkout or a distribution manifest')
if any(f.is_symlink() or not f.resolve().is_relative_to(root) or f.is_relative_to('validation/data') for f in files):
    raise ValueError('Unsafe release path')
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
