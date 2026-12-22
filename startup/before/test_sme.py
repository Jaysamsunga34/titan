"""Development-only cases covering streaming ZA edges and fallback."""
import unittest
from unittest.mock import patch
import torch
from torch import nn
import titan,sme

class MatrixTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(517)

    @unittest.skipUnless(sme.available(),'requires 512-bit streaming SME')
    def test_tails(self):
        for m,k,n in [(1,1,1),(15,17,16),(16,7,31),(17,15,32),(31,32,33),
                      (32,64,128),(33,27,41),(47,31,48),(65,55,67)]:
            with self.subTest(shape=(m,k,n)):
                net=nn.Sequential(nn.Linear(k,n,bias=m%2==0),nn.ReLU(),nn.Linear(n,5)).eval()
                x=torch.randn(m,k)
                p=titan.compile(net,(x,),opt_level=2,schedule=(32,True,32))
                for val in (x,-x,torch.zeros_like(x)):
                    torch.testing.assert_close(p(val),net(val),atol=1e-5,rtol=1e-4)

    def test_scratch_fallback(self):
        net=nn.Sequential(nn.Linear(64,128)).eval()
        x=torch.randn(32,64)
        limit=titan.compile(net,(x,),opt_level=2).bytes
        p=titan.compile(net,(x,),opt_level=3,max_scratch=limit)
        self.assertLessEqual(p.bytes,limit)
        torch.testing.assert_close(p(x),net(x),atol=1e-5,rtol=1e-4)
        with self.assertRaisesRegex(ValueError,'scratch'):
            titan.compile(net,(x,),opt_level=3,max_scratch=1)

    def test_without_sme(self):
        net=nn.Sequential(nn.Linear(64,128)).eval()
        x=torch.randn(32,64)
        with patch('sme.available',return_value=False):
            p=titan.compile(net,(x,),opt_level=3)
            self.assertNotIn('arm_sme.h',p.source.read_text())
            torch.testing.assert_close(p(x),net(x),atol=1e-5,rtol=1e-4)

    @unittest.skipUnless(sme.available(),'requires 512-bit streaming SME')
    def test_residual(self):
        from holdout import Residual
        class Shared(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc=nn.Linear(37,37)
            def forward(self,x):
                y=self.fc(x)
                return (x+y)+y
        x=torch.randn(35,37)
        for net,fused in [(Residual(37,53),True),(Shared(),False)]:
            net.eval()
            p=titan.compile(net,(x,),opt_level=2,schedule=(32,True,32))
            self.assertEqual('auto src=x+' in p.source.read_text(),fused)
            torch.testing.assert_close(p(x),net(x),atol=1e-5,rtol=1e-4)
