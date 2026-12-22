"""Eager baseline with the same binary request and response frames."""
import sys,struct,time,torch
from torch import nn
torch.set_num_threads(1)
# Only read benchmark-owned state dictionaries.
with torch.inference_mode():
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from workloads import cases
    _,shape,make=cases[int(sys.argv[1])]
    net=make().eval()
    net.load_state_dict(torch.load(sys.argv[2],weights_only=True))
    while header:=sys.stdin.buffer.read(4):
        data=bytearray(sys.stdin.buffer.read(struct.unpack('<I',header)[0]))
        x=torch.frombuffer(data,dtype=torch.float32).reshape(*shape)
        t=time.perf_counter_ns()
        y=net(x)
        ns=time.perf_counter_ns()-t
        raw=y.numpy().tobytes()
        sys.stdout.buffer.write(struct.pack('<IQ',len(raw),ns)+raw)
        sys.stdout.buffer.flush()
