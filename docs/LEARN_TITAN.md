# Follow one matrix

Start at demo.demo, then titan.compile and ir.lower. Try this from the project directory with .venv/bin/python.

    import torch, titan
    from torch import nn
    net = nn.Sequential(nn.Linear(3,2), nn.ReLU()).eval()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.,0.,-1.],[0.,2.,1.]]))
        net[0].bias.copy_(torch.tensor([1.,-1.]))
    x = torch.tensor([[1.,2.,3.],[-1.,0.,2.]])
    print(torch.fx.symbolic_trace(net).graph)
    p = titan.compile(net,(x,),opt_level=1)
    print(p.explain(), p(x), p.source.read_text())

The FX trace in compact form is

    input_1 = placeholder(input)
    _0 = call_module(0, input_1)
    _1 = call_module(1, _0)
    return _1

Each row of W is one output feature. Row one of X gives 1 − 3 + 1 = −1 and 4 + 3 − 1 = 6. Row two gives −1 − 2 + 1 = −2 and 0 + 2 − 1 = 1. ReLU produces [[0,6],[0,1]].

The original IR uses v0 for X, v1 for W and v2 for bias. v3 is mm(0,1,2) with trans=True. v4 is relu(3), and v5 returns v4. ir.verify checks that operands exist before use and that dimensions match. ir.reference can evaluate this graph independently.

ir.optimize merges v3 into v4. Now v4 is mm(0,1,2) with trans=True and relu=True. A second consumer of v3 would need the original signed values, so the use counter forbids this rewrite. In ir.plan the original v3 and v4 overlap at the activation step. Four floats occupy 16 bytes each, rounded to 64-byte slots at offsets 0 and 64. Fusion leaves one 64-byte slot at offset 0. Input, frozen parameters and returned storage remain separate.

backend.emit generates the following inner computation for O1, with whitespace adjusted.

    for(long i=0;i<2;++i){
      for(long j=0;j<2;++j){
        float sum=0;
        for(long p=0;p<3;++p) sum+=v0[i*3+p]*v1[j*3+p];
        float z=sum+v2[j]; v4[i*2+j]=z<0?0:z;
      }
    }

Program copies v4 to the output in generated code. Program.bind prepares the call and keeps tensors alive. A normal call allocates fresh output and scratch. Prebinding is for fixed buffers during timing.

At O2, a tile holds several output columns. Packing changes W into K by N order so consecutive columns share a contiguous run. Each input scalar feeds several accumulators. The final tile stops at N. Bias and ReLU wait until all K products have contributed. More columns can increase register pressure. Even a faster native loop can lose end to end once validation, allocation, output copying and dispatch are counted.
