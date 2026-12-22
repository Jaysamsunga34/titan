import subprocess,struct,sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
binary=root/'titan'
def frame(x):return struct.pack('<I',len(x))+x
for mode in ('fp','w8'):
    model=root/'v2'/(mode+'.titan')
    x=(root/'v2/input.f32').read_bytes()
    expected=(root/'v2'/(mode+'.f32')).read_bytes()
    inputs=[x,x[:len(x)//5],bytes(len(x)*2),x]
    cmd=[binary,model]
    raw=subprocess.check_output(cmd+['--serve'],input=b''.join(map(frame,inputs)))
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'input'
        for i,data in enumerate(inputs):
            f.write_bytes(data)
            ref=subprocess.check_output(cmd+[f])
            if i==0:assert ref==expected
            assert raw.startswith(frame(ref))
            raw=raw[len(ref)+4:]
        assert not raw
        for bad in (b'xx',frame(b''),frame(b'x'),frame(x)[:-1],struct.pack('<I',2**31)):
            assert subprocess.run(cmd+['--serve'],input=bad,capture_output=True).returncode==1
        f.write_bytes(model.read_bytes()[:-1])
        assert subprocess.run([binary,f,'--serve'],input=b'',capture_output=True).returncode==1
print('Both storage modes: variable batches, persistent parity and invalid input checks passed.')
