import unittest
import numpy as np
from cnn112_eval import portrait_input, hit, monitor, metrics


class TestLong(unittest.TestCase):
    def test_pad(self):
        image,t=portrait_input(np.zeros((256,512,3),np.uint8))
        sx,sy,x,y=t
        self.assertEqual(image.shape,(640,640))
        self.assertAlmostEqual(sx*512,213)
        self.assertAlmostEqual(sy*256,107)
        self.assertEqual(int(image[y,x]),0)
        self.assertEqual(int(image[y-1,x]),114)

    def test_match(self):
        g=np.array([10,10,60,60])
        self.assertFalse(hit([],g))
        self.assertTrue(hit(np.array([[10,10,30,60,.8]]),g))
        self.assertFalse(hit(np.array([[10,10,29,60,.8]]),g))

    def test_threshold(self):
        gt={'face':np.array([[0,0,30,30]])}
        pred={'face':np.array([[0,0,30,30,.43]])}
        meta={'face':(0,(1,1,0,0))}
        a,b=[metrics(pred,gt,meta,t) for t in [.5,.4]]
        self.assertEqual((a['tp'],b['tp']),(0,1))
        self.assertEqual(a['ap50'],b['ap50'])

    def test_split(self):
        x,m,g=monitor()
        self.assertEqual(len(x),192)
        self.assertEqual(sum(map(len,g.values())),2508)
