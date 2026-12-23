import unittest
import torch
from torch import nn
import titan, dashboard
from pathlib import Path

class AuditTests(unittest.TestCase):
    def setUp(self):
        self.x=torch.ones(3,2)
        self.net=nn.Sequential(nn.Linear(2,3),nn.ReLU()).eval()

    def test_no_silent_hook_loss(self):
        for layer in (self.net,self.net[0]):
            for method in (layer.register_forward_hook,layer.register_forward_pre_hook):
                handle=method(lambda *args: None)
                try:
                    with self.assertRaisesRegex(ValueError,'hook'):
                        titan.compile(self.net,(self.x,))
                finally:
                    handle.remove()

    def test_reject_ambiguous_arguments(self):
        for args in [dict(opt_level=True),dict(opt_level=1.0),dict(schedule=()),dict(schedule=(16,True,32.0)),
                     dict(disable=['fues']),dict(max_scratch=-1),dict(schedule=(16,1,6))]:
            with self.subTest(args=args),self.assertRaises(ValueError):
                titan.compile(self.net,(self.x,),**args)

    def test_dashboard_consistency(self):
        self.assertEqual(Path('index.html').read_text(),dashboard.render())
        with self.assertRaises(ValueError):
            dashboard.summarize({'results':[]})
