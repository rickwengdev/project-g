import unittest
import numpy as np
from verified_portrait import confirmed
from verified_controls import stats


class VerifiedTests(unittest.TestCase):
    def test_same_view_cannot_confirm_itself(self):
        rows=np.array([[5,8,90,110,.95],[11,9,91,110,.9]],dtype='f')
        self.assertEqual(confirmed([rows,rows[:0]],(300,300)).shape,(0,5))

    def test_multi_view_beats_larger_distractor(self):
        rows=np.array([[5,8,90,110,.95],[141,9,140,182,.65]],dtype='f')
        np.testing.assert_allclose(confirmed([rows,rows],(300,300)),rows[:1],atol=1e-4)

    def test_edge_clip(self):
        r=np.array([[-10,5,80,100,.6]],dtype='f')
        np.testing.assert_allclose(confirmed([r,r],(200,300)),[[0,5,70,100,.6]],atol=1e-4)

    def test_count_misses(self):
        s=stats([.5,.75,-1,0,.49])
        self.assertEqual((s['hits'],s['empty'],s['wrong'],s['hits75']),(2,1,2,1))

class GuidedTests(unittest.TestCase):
    def test_clear_or_ambiguous(self):
        from guided_portrait import GuidedPortrait
        from unittest.mock import Mock
        net=Mock()
        d=GuidedPortrait(net)
        frame=np.zeros((300,300,3),np.uint8)
        rows=np.array([[10,20,110,120,.91],[160,15,105,119,.9]],dtype='f')
        d.fallback=Mock(return_value=rows[1:])
        net.detect.return_value=rows[:1]
        np.testing.assert_allclose(d(frame),rows[:1])
        d.fallback.assert_not_called()
        net.detect.return_value=rows
        np.testing.assert_allclose(d(frame),rows[1:])
        net.detect.return_value=rows[:0]
        np.testing.assert_allclose(d(frame),rows[1:])
        self.assertEqual(d.fallback.call_count,2)

class StableTests(unittest.TestCase):
    def test_review_single_scale(self):
        from stable_portrait import StablePortrait,AdaptivePortrait
        row=np.array([[30,28,95,120,.9]],dtype='f')
        self.assertEqual(len(StablePortrait.select([row,row[:0]],(240,240))),0)
        np.testing.assert_allclose(StablePortrait.select([row,row],(240,240)),row,atol=1e-4)

    def test_keep_bottom_edge(self):
        from stable_portrait import StablePortrait,AdaptivePortrait
        from unittest.mock import patch
        row=np.array([[30,28,95,120,.9]],dtype='f')
        with patch.object(AdaptivePortrait,'batch',return_value=[row.copy()]):
            out=StablePortrait(None,None)(np.zeros((200,200,3),np.uint8))
        np.testing.assert_allclose(out,[[30,33,95,115,.9]],atol=1e-4)
