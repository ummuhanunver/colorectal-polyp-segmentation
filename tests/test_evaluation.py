import unittest
import numpy as np
from PIL import Image
from evaluation import evaluate, failure_metrics, wipe
class TestEvaluation(unittest.TestCase):
    def test_overlap(self):
        a=Image.fromarray(np.array([[255,255],[0,0]],dtype=np.uint8)); b=Image.fromarray(np.array([[255,0],[255,0]],dtype=np.uint8))
        d,i,e=evaluate(a,b); self.assertAlmostEqual(d,.5); self.assertAlmostEqual(i,1/3); self.assertEqual(e.getpixel((1,0)),(255,110,110))
        self.assertEqual(failure_metrics(a,a)['boundary_error'],0)
    def test_empty(self):
        a=Image.new('L',(8,8)); self.assertEqual(evaluate(a,a)[:2],(1,1))
    def test_wipe(self):
        a=Image.new('RGB',(8,8)); b=Image.new('RGB',(8,8),'white'); self.assertEqual(wipe(a,b,100).tobytes(),b.tobytes())
