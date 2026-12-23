import unittest
import numpy as np
from adaptive_portrait import AdaptivePortrait
from course_demo import detectors
from app import demo_frames


class RuntimeTests(unittest.TestCase):
    def test_portrait_off_center_and_clipping(self):
        a=np.array([[-5,10,100,110,.8],[360,100,12,18,.97]],dtype='f')
        out=AdaptivePortrait.select([a],(400,800))
        np.testing.assert_allclose(out,[[0,10,95,110,.8]],atol=1e-4)

    def test_portrait_empty(self):
        self.assertEqual(AdaptivePortrait.select([np.empty((0,5))],(400,800)).shape,(0,5))

    def test_multiscale_vote(self):
        a=np.array([[50,50,100,110,.6],[280,160,100,110,.85]],dtype='f')
        b=np.array([[60,50,100,110,.6]],dtype='f')
        out=AdaptivePortrait.select([a,b],(400,400))
        self.assertAlmostEqual(out[0,0],55,places=4)

    def test_gui_replay(self):
        opts=detectors(lambda im: [])
        _,known,unknown=demo_frames()
        self.assertEqual(len(opts),6)
        for key,det in opts.items():
            if not hasattr(det,'cnn'):
                continue
            a=det(known)
            b=det(unknown)
            c=det(known)
            self.assertEqual(a.shape[1],15,key)
            self.assertTrue(np.isfinite(b).all())
            np.testing.assert_allclose(a,c,atol=1e-4)
            if det.score==.491:
                np.testing.assert_array_equal(det(np.zeros_like(known)),np.empty((0,15)))
