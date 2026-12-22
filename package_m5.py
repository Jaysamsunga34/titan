"""Build on the target hardware. The deliverable has no compiler dependency."""
import base64,csv,hashlib,io,json,subprocess,tempfile,zipfile
from pathlib import Path
import backend,reusable,sme

root=Path(__file__).resolve().parent
dest=root/'deployment'
tag='cp311-none-macosx_27_0_arm64'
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
       info+'/METADATA':b'Metadata-Version: 2.1\nName: titan-m5\nVersion: 0.1.0\nRequires-Python: >=3.11,<3.12\nRequires-Dist: torch>=2.15\nSummary: Titan CPU inference for Apple M5 only\n\n',
       info+'/WHEEL':f'Wheel-Version: 1.0\nGenerator: titan\nRoot-Is-Purelib: false\nTag: {tag}\n'.encode()}
# Bundle the frontend, runtime and ABI in one module. Avoid circular imports
# and skip scratch planning code unused by the fixed SME workspace.
runtime=files['titan_m5/__init__.py'].decode()
runtime=runtime.replace('from .ir import check,lower,optimize,reference','').replace('from .shared import match,Shared','')
front=files.pop('titan_m5/ir.py').decode().split('def plan(')[0]
binder=files.pop('titan_m5/shared.py').decode().replace('from . import ROOT,check,digest,library','')
files['titan_m5/__init__.py']=(runtime+'\n'+front+'\n'+binder).encode()
# Ship CPython 3.11 bytecode and readable source alongside the native kernel.
import py_compile,sys
assert sys.version_info[:2]==(3,11)
with tempfile.TemporaryDirectory() as tmp:
    module=Path(tmp)/'__init__.py'
    code=files.pop('titan_m5/__init__.py').replace(b'from .manifest import SHA256',files.pop('titan_m5/manifest.py'))
    module.write_bytes(code)
    bytecode=py_compile.compile(str(module),dfile='titan_m5/__init__.py',doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
    files['titan_m5/__init__.pyc']=Path(bytecode).read_bytes()
    files['titan_m5/runtime.py.txt']=code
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
