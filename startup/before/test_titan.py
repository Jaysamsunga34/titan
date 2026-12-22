import unittest
import torch
from torch import nn
import titan


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(5,5))
        self.b = nn.Parameter(torch.randn(5))

    def forward(self, x):
        return torch.relu(x @ self.w + self.b) + x


class Tests(unittest.TestCase):
    def test_graphs(self):
        torch.manual_seed(19)
        x = torch.randn(3,5)
        for model in [Residual(), nn.Sequential(nn.Linear(5,7,bias=False))]:
            model.eval()
            ref = model(x).detach()
            program = titan.compile(model,(x,))
            with torch.no_grad():
                for p in model.parameters():
                    p.zero_()
            torch.testing.assert_close(program(x),ref,rtol=1e-4,atol=1e-5)
            for bad in [x.double(), x.T, x[:2], x.clone().requires_grad_()]:
                with self.assertRaises(ValueError):
                    program(bad)

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            titan.compile(nn.Sequential(nn.Sigmoid()).eval(),(torch.ones(1,5),))

class Shared(nn.Module):
    def forward(self,x):
        z=x@x
        return z+torch.relu(z)

class Fold(nn.Module):
    def __init__(self):
        super().__init__()
        self.b=nn.Parameter(torch.randn(5))
    def forward(self,x):
        unused=x+x
        return x+(self.b+self.b)

class Bias(nn.Module):
    def __init__(self):
        super().__init__()
        self.b=nn.Parameter(torch.randn(5))
    def forward(self,x):
        return torch.relu(x@x+self.b)

class CompilerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x=torch.randn(5,5)
        self.net=nn.Sequential(nn.Linear(5,7),nn.ReLU(),nn.Linear(7,5),nn.ReLU(),nn.Linear(5,3)).eval()

    def build(self,net=None,level=1,**kw):
        net=self.net if net is None else net.eval()
        p=titan.compile(net,(self.x,),opt_level=level,**kw)
        torch.testing.assert_close(p(self.x),net(self.x),rtol=1e-4,atol=1e-5)
        return p

    def test_passes(self):
        p=self.build(Fold())
        self.assertEqual(sum(v.op=='add' for v in p.graph),1)
        for name in ['fold','dead']:
            self.assertEqual(sum(v.op=='add' for v in self.build(Fold(),disable=[name]).graph),2)
        self.assertFalse(any(v.relu for v in self.build(Shared()).graph))
        self.assertTrue(any(v.relu and len(v.args)==3 for v in self.build(Bias()).graph))
        self.assertFalse(any(v.relu for v in self.build(Bias(),disable=['fuse']).graph))
        self.assertLess(self.build().bytes,self.build(disable=['reuse']).bytes)
        with self.assertRaisesRegex(ValueError,'scratch'):
            self.build(max_scratch=1)

    def test_schedules(self):
        from tuning import SPACE
        for s in SPACE:
            code=self.build(level=2,schedule=s).source.read_text()
            self.assertEqual('acc[' in code,bool(s[0]))
            self.assertEqual('p*7+j' in code,s[1])
        self.build(level=3)

    def test_independent(self):
        import concurrent.futures as futures
        from unittest.mock import patch
        p=self.build()
        q=self.build(nn.Sequential(nn.Linear(5,7),nn.ReLU(),nn.Linear(7,5),nn.ReLU(),nn.Linear(5,3)))
        self.assertTrue(q.hit)
        self.assertFalse(torch.equal(q(self.x),p(self.x)))
        xs=[torch.randn_like(self.x) for _ in range(16)]
        refs=[self.net(x) for x in xs]
        with patch.object(nn.Linear,'forward',side_effect=AssertionError),patch('titan.reference',side_effect=AssertionError),futures.ThreadPoolExecutor(4) as pool:
            for actual,expected in zip(pool.map(p,xs),refs):
                torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-5)

    def test_cache(self):
        from unittest.mock import patch
        import tempfile,pathlib
        with tempfile.TemporaryDirectory() as tmp,patch('backend.ROOT',pathlib.Path(tmp)):
            p=self.build()
            (p.source.parent/'sha256').write_text('invalid')
            self.assertFalse(self.build().hit)

    def test_interpreter(self):
        import ir
        g,w=ir.lower(self.net,self.x)
        torch.testing.assert_close(ir.reference(g,w,self.x),self.net(self.x))
        with self.assertRaises(ValueError):
            ir.verify(g[::-1])

class BlockedTests(unittest.TestCase):
    def test_tails_and_fanout(self):
        torch.manual_seed(73)
        for m,k,n in [(17,13,19),(33,23,1),(2,7,35),(32,21,24)]:
            x=torch.randn(m,k)
            layer=nn.Linear(k,n,bias=n!=1)
            net=nn.Sequential(layer,nn.ReLU()).eval()
            ref=net(x)
            for s in [(16,True,4),(24,True,4),(8,True,8),(32,True,2)]:
                p=titan.compile(net,(x,),opt_level=2,schedule=s)
                self.assertIn('ext_vector_type',p.source.read_text())
                torch.testing.assert_close(p(x),ref,rtol=1e-4,atol=1e-5)

    def test_shared_weight(self):
        torch.manual_seed(75)
        layer=nn.Linear(19,19)
        net=nn.Sequential(layer,nn.ReLU(),layer).eval()
        x=torch.randn(35,19)
        for level in (2,3):
            p=titan.compile(net,(x,),opt_level=level)
            torch.testing.assert_close(p(x),net(x),rtol=1e-4,atol=1e-5)
