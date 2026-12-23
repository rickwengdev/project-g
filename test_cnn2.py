from pathlib import Path
import unittest
import numpy as np
import torch
from cnn2 import Detector, encode, tiles, relocate, ciou, objective
from cnn2_infer import attach_points, decode


class Gen2Tests(unittest.TestCase):
    def test_exact_and_displaced(self):
        a = torch.tensor([[0.,0.,0.,0.],[1.,0.,0.,0.]],requires_grad=True)
        out = ciou(a,torch.zeros_like(a))
        self.assertAlmostEqual(out[0].item(),0,places=5)
        self.assertAlmostEqual(out[1].item(),.5+1/25,places=5)
        out.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())

    def test_aspect_ratio(self):
        p = torch.tensor([[0.,0.,1.,-1.]])
        t = torch.tensor([[0.,0.,-1.,1.]])
        self.assertGreater(ciou(p,t).item(),1.)

    def test_mosaic(self):
        images = torch.arange(4).view(1,4,1,1).expand(1,4,2,2)
        self.assertEqual(tiles(images)[0,::2,::2].tolist(),[[0,1],[2,3]])
        for w in (24,100,256):
            row = encode([[20,40,w,w]],(1,1,0,0),2)
            q = relocate(torch.tensor([[row]*4]))
            pred = np.zeros((8400,5),np.float32)
            for a in q[0]:
                pred[int(a[0])] = [1,*a[3:].tolist()]
            boxes = decode(pred,(1,1,0,0))
            np.testing.assert_allclose(boxes[:,:2],[[10,20],[330,20],[10,340],[330,340]],atol=1e-4)
            np.testing.assert_allclose(boxes[:,2:4],w/2,atol=1e-4)

    def test_detector(self):
        for fpn in (True,False):
            model = Detector(fpn)
            p = model(torch.randn(1,1,640,640))
            self.assertEqual(tuple(p.shape),(1,8400,5))
            target = torch.tensor([encode([[30,30,20,20],[60,70,70,70],[200,120,180,200]],(1,1,0,0))])
            objective(p,target,fpn).backward()
            self.assertTrue(all(i.grad is not None and torch.isfinite(i.grad).all() for i in model.parameters()))

    def test_points_preserve_cnn(self):
        boxes = np.array([[20,30,40,50,.7],[150,90,50,60,.9]])
        pts = np.zeros((2,15))
        pts[0,:4] = (18,30,40,50)
        pts[1,:4] = (110,400,40,50)
        pts[:,4:14] = 15
        r = attach_points(boxes,pts)
        np.testing.assert_allclose(r[:,[0,1,2,3,14]],boxes)
        self.assertTrue((r[0,4:14]==15).all() and (r[1,4:14]==0).all())


@unittest.skipUnless((Path(__file__).parent/'data/course_cnn/v2/full.pt').exists(),
                     'Need a trained CNN 2')
class DeploymentTests(unittest.TestCase):
    def test_cpu_forward_and_decode(self):
        from cnn2_infer import Predictor
        model = Predictor(device='cpu')
        pred = model.batch(np.full((1,640,640),114,np.uint8))
        self.assertEqual(pred.shape,(1,8400,5))
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue((pred[:,:,0]>=0).all() and (pred[:,:,0]<=1).all())

    def test_preserve_no_detections(self):
        from cnn2_infer import Hybrid
        model = Hybrid(lambda image: np.empty((0,5)),lambda image: self.fail('Unneeded landmarks'))
        self.assertEqual(model(None).shape,(0,15))
