import subprocess,json,tempfile
from pathlib import Path
import torch
from cnn_cases import cases
from export_cnn import export_cnn
torch.set_num_threads(1)
torch.manual_seed(19)
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    src=Path('v4/original.hpp').read_text()
    src='''static unsigned long long costs[4];
struct Dump{~Dump(){for(auto n:costs)fprintf(stderr,"%llu ",n);}} dump;
#define TICK(x) do{auto u=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);costs[x]+=u-clock0;clock0=u;}while(0)
'''+src.replace('long len=oh','auto clock0=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);long len=oh').replace('            return;','            TICK(3);return;').replace('float sx=pack8','TICK(0);float sx=pack8').replace('dot8(packed','TICK(1);dot8(packed').replace('sx,out,k,n,len,relu);','sx,out,k,n,len,relu);TICK(2);')
    (d/'profile.cpp').write_text(Path('main.cpp').read_text().replace('#include "graph.hpp"',src))
    subprocess.run(['clang++','-O3','-std=c++17','-mcpu=native','-ffp-contract=off',d/'profile.cpp','kernel.cpp','conv.cpp','int8.cpp','-o',d/'profile'],check=True)
    results={}
    for name,shape,make in cases:
        x=torch.randn(shape)
        export_cnn(make().eval(),x,d/'m',True)
        x.numpy().tofile(d/'x')
        r=subprocess.run([d/'profile',d/'m',d/'x','--bench'],capture_output=True,check=True)
        vals=[int(v)/241000 for v in r.stderr.split()[-4:]]
        results[name]=dict(zip(['patch_us','quant_pack_us','dot_epilogue_us','pool_us'],vals))
        print(name,vals)
    Path('v4/profile.json').write_text(json.dumps(results,indent=2))
