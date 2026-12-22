import unittest
from unittest.mock import patch
import torch
from torch import nn
import titan
from hardware.compare import Residual

class Dispatch(unittest.TestCase):
    def test_selection(self):
        with patch('metal_backend.Metal',return_value='tile'),patch('metal_backend.DenseMetal',return_value='dense'):
            x=torch.zeros(448,384)
            for model in (nn.Sequential(nn.Linear(384,400),nn.ReLU()),Residual(384,400)):
                model.eval()
                def compile_for(inputs=x,target='metal',level=2):
                    return titan.compile(model,(inputs,),target=target,opt_level=level)
                self.assertEqual(compile_for(),'dense')
                self.assertEqual(compile_for(x[:447]),'tile')
                self.assertEqual(compile_for(target='metal_tiled'),'tile')
                self.assertEqual(compile_for(level=0),'tile')
            for model in (nn.Sequential(nn.Linear(384,400)),nn.Sequential(nn.Linear(384,400,bias=False),nn.ReLU())):
                self.assertEqual(titan.compile(model.eval(),(x,),target='metal',opt_level=2),'tile')

    def test_linux_default(self):
        with patch('platform.system',return_value='Linux'),patch('titan.Program') as program,patch('platform.machine',return_value='aarch64'):
            model=nn.Sequential(nn.Linear(137,139),nn.ReLU()).eval()
            for m,rows in [(255,4),(256,6)]:
                titan.compile(model,(torch.zeros(m,137),),opt_level=2)
                self.assertEqual(program.call_args.args[-1],rows)
