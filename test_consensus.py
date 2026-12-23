import unittest
import json
import numpy as np
from consensus import fusion,overlap,CONFIG,OUT
from course_demo import detectors


class ConsensusTests(unittest.TestCase):
    def test_suppresses_isolated_detection(self):
        a = np.array([[30,20,70,90,.8]],dtype='f')
        empty = np.empty((0,5),dtype='f')
        self.assertEqual(len(fusion([empty]*6)),0)
        isolated = fusion([a]+[empty]*5)
        common = fusion([a]*6)
        self.assertLess(isolated[0,4],.491)
        np.testing.assert_allclose(common,a,atol=1e-4)
        self.assertEqual(overlap(a,a)[0,0],1.)

    def test_calibration_and_datasets(self):
        policy=json.loads((OUT/'policy.json').read_text())
        self.assertEqual(policy['config'],CONFIG)
        self.assertEqual(policy['threshold'],min(policy['monitor'],policy['fddb_dev']))
        for f in ['fddb','wider']:
            result=json.loads((OUT/(f+'.json')).read_text())
            self.assertAlmostEqual(result['tp']/result['faces'],result['recall'])
            self.assertAlmostEqual(result['tp']/(result['tp']+result['fp']),result['precision'])

    def test_independent_counts(self):
        r=json.loads((OUT/'independent.json').read_text())
        self.assertEqual(r['baseline']['images'],r['consensus']['images'])
        for k in ('native','cropped'):
            d=r[k]
            self.assertEqual(d['old']+d['gained']-d['lost'],d['new'])
            self.assertEqual(d['misses']+d['new'],d['n'])
