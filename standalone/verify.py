"""Development tests for the released native executable."""
from pathlib import Path
import subprocess,tempfile,struct
root=Path(__file__).resolve().parent
def invoke(model,x):
    return subprocess.run([root/'titan',model,x],env={'PATH':'/nonexistent'},capture_output=True)
x=root/'input.f32'
model=root/'model.titan'
assert invoke(model,x).stdout==(root/'expected.f32').read_bytes()
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'bad'
    for bad in (b'',b'bad',model.read_bytes()[:-1],b'TITAN001'+struct.pack('<6I',2,1,1,2,0,0),b'TITAN001'+bytes([255])*24):
        f.write_bytes(bad)
        assert invoke(f,x).returncode==1
    f.write_bytes(b'xxx')
    assert invoke(model,f).returncode==1
    f.write_bytes(x.read_bytes()[:128*4])
    assert invoke(model,f).stdout==(root/'expected.f32').read_bytes()[:128*4]
print('Native fixture, batch-one tail and invalid file checks passed.')
