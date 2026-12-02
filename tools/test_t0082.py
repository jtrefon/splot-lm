"""CPU checks for T0082 corpus/analysis helpers."""
from __future__ import annotations
import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import t0082_common as common
import t0082_analysis as analysis

class T0082Tests(unittest.TestCase):
 def test_constants(self):
  self.assertEqual(common.MIN_ADMITTED,30_000_000)
  self.assertEqual(common.TARGET_RESERVOIR,100_000_000)
  self.assertEqual(common.TOKENIZER,'4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc')
 def test_bootstrap_deterministic(self):
  a=analysis.bootstrap([.01,.02,-.01],samples=100,seed=7)
  b=analysis.bootstrap([.01,.02,-.01],samples=100,seed=7)
  self.assertEqual(a,b);self.assertLessEqual(a['ci95'][0],a['mean']);self.assertGreaterEqual(a['ci95'][1],a['mean'])
 def test_trajectory_shape(self):
  self.assertEqual(analysis.THRESHOLDS,('6000000','12000000','final'))
  self.assertEqual(analysis.ARMS,('I0','I1'))
if __name__=='__main__':unittest.main(verbosity=2)
