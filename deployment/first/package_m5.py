"""Build on the target hardware. The deliverable has no compiler dependency."""
import base64,csv,hashlib,io,json,subprocess,tempfile,zipfile
from pathlib import Path
import backend,reusable,sme

root=Path(__file__).resolve().parent
dest=root/'deployment'
tag='py3-none-macosx_27_0_arm64'
dist='titan_m5-0.1.0'
info=dist+'.dist-info'
if not sme.available() or 'Chip: Apple M5' not in backend.hardware():
    raise SystemExit('Build requires the Apple M5 target')
src=reusable.source()+'\nextern "C" __arm_locally_streaming int width(){return svcntw();}\n'
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    (folder/'kernel.cpp').write_text(src)
    flags=backend.FLAGS+['-mcpu=native','-mmacosx-version-min=27.0','-Wl,-install_name,@rpath/kernel.dylib']
    subprocess.run(flags+['kernel.cpp','-o','kernel.dylib'],cwd=folder,check=True)
    binary=(folder/'kernel.dylib').read_bytes()
    subprocess.run(['codesign','--verify','kernel.dylib'],cwd=folder,check=True)
    subprocess.run(['otool','-L','kernel.dylib'],cwd=folder,check=True)

# Reuse the compiler's actual binder and ABI without shipping its build machinery.
methods=(root/'backend.py').read_text().split('    def explain(self):',1)[1]
binding=(root/'reusable.py').read_text().split('def match(g):',1)[1].split('def prepare():',1)[0]
shared="""import ctypes,time,torch
from . import ROOT,check,digest,library
class Program:
    def explain(self):"""+methods+'\ndef match(g):'+binding.replace('be.Program','Program').replace('be.ROOT','ROOT').replace('be.digest','digest')
files={'titan_m5/__init__.py':(dest/'runtime/__init__.py').read_bytes(),
       'titan_m5/ir.py':(root/'ir.py').read_bytes(),'titan_m5/shared.py':shared.encode(),
       'titan_m5/kernel.cpp':src.encode(),'titan_m5/kernel.dylib':binary,
       'titan_m5/manifest.py':f"SHA256={hashlib.sha256(binary).hexdigest()!r}\n".encode(),
       info+'/METADATA':b'Metadata-Version: 2.1\nName: titan-m5\nVersion: 0.1.0\nRequires-Python: >=3.11\nRequires-Dist: torch>=2.15\nSummary: Titan CPU inference for Apple M5 only\n\n',
       info+'/WHEEL':f'Wheel-Version: 1.0\nGenerator: titan\nRoot-Is-Purelib: false\nTag: {tag}\n'.encode()}
record=io.StringIO()
writer=csv.writer(record)
for name,data in files.items():
    checksum=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
    writer.writerow([name,'sha256='+checksum,len(data)])
writer.writerow([info+'/RECORD','',''])
files[info+'/RECORD']=record.getvalue().encode()
wheel=dest/(dist+'-'+tag+'.whl')
with zipfile.ZipFile(wheel,'w',zipfile.ZIP_DEFLATED) as archive:
    for name,data in files.items():archive.writestr(name,data)
print(wheel)
