from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase,skipUnless
from unittest.mock import patch
import torch
from torch import nn
import titan,sme,reusable
from holdout import Residual

class StartupTests(TestCase):
    def setUp(self):
        torch.manual_seed(312)

    def test_direct_lowering(self):
        from ir import lower
        class Wrapped(nn.Module):
            def __init__(self,layers):
                super().__init__()
                self.layers=layers
            def forward(self,x):
                return self.layers(x)
        x=torch.randn(3,11)
        layers=nn.Sequential(nn.Linear(11,8),nn.ReLU(),nn.Linear(8,9,bias=False)).eval()
        direct,w=lower(layers,x)
        traced,q=lower(Wrapped(layers).eval(),x)
        self.assertEqual(direct,traced)
        for i in w: torch.testing.assert_close(w[i],q[i])
        layers[1]=nn.ReLU(inplace=True).eval()
        with self.assertRaises(ValueError): lower(layers,x)

    def test_eligibility(self):
        from ir import lower,optimize
        for net in (nn.Sequential(nn.Linear(64,64,bias=False)),nn.Sequential(nn.Linear(64,64),nn.ReLU())):
            g,w=lower(net.eval(),torch.randn(32,64))
            self.assertIsNone(reusable.match(optimize(g,w,titan.PASSES)[0]))

    @skipUnless(sme.available(),'requires SME')
    def test_shared_code_and_owners(self):
        reusable.prepare()
        jobs=[]
        sources=set()
        with patch('subprocess.run',side_effect=AssertionError('unexpected compile')):
            for m,k,n in [(32,64,128),(47,63,48),(128,256,256),(97,191,283)]:
                for family in ('linear','mlp','residual'):
                    net=Residual(k,n)
                    if family=='linear': net=nn.Sequential(net.layers[0])
                    if family=='mlp':net=net.layers
                    net.eval()
                    x=torch.randn(m,k)
                    p=titan.compile(net,(x,),opt_level=3)
                    self.assertIsInstance(p,reusable.Shared)
                    sources.add(p.source)
                    jobs.append((p,-x,net(-x).detach()))
                    with torch.no_grad():
                        for param in net.parameters(): param.zero_()
        self.assertEqual(len(sources),1)
        def check(job):
            p,x,ref=job
            torch.testing.assert_close(p(x),ref,atol=1e-5,rtol=1e-4)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(check,jobs*2))

    @skipUnless(sme.available(),'requires SME')
    def test_budget_and_retune(self):
        net=nn.Sequential(nn.Linear(64,128)).eval()
        x=torch.randn(32,64)
        p=titan.compile(net,(x,),opt_level=3)
        self.assertEqual(p.bytes,32*64*4)
        with self.assertRaisesRegex(ValueError,'scratch'):
            titan.compile(net,(x,),opt_level=3,max_scratch=1)
        q=titan.compile(net,(x,),opt_level=3,retune=True)
        self.assertNotIsInstance(q,reusable.Shared)
        torch.testing.assert_close(p(x),q(x),atol=1e-5,rtol=1e-4)
