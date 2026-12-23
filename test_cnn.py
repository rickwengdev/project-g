import unittest
import numpy as np
import torch
from cnn_train import FaceCNN, loss_fn
from cnn_eval import decode, metrics


class DetectorTests(unittest.TestCase):
    def test_all_layers_trainable(self):
        net = FaceCNN()
        x = torch.randn(2,3,224,224)
        p = net(x)
        self.assertEqual(tuple(p.shape),(2,28,28,5))
        t = torch.zeros_like(p)
        t[:,10,12,0] = 1.
        loss_fn(p,t).backward()
        for name, param in net.named_parameters():
            self.assertTrue(param.requires_grad and param.grad is not None, name)
            self.assertTrue(torch.isfinite(param.grad).all(),name)

    def test_inverse_letterbox_and_nms(self):
        row = np.zeros((28,28,5))
        row[3,4] = [.9,0,0,0,0]
        row[3,5] = [.8,-1,0,0,0]
        np.testing.assert_allclose(decode(row,(.5,.5,8,0)),[[32,32,48,48,.9]])

    def test_duplicate_and_empty_ground_truth(self):
        gt = {'a':np.array([[0,0,20,20]]),'b':np.empty((0,4))}
        pred = {'a':np.array([[0,0,20,20,.9],[0,0,20,20,.8]]),
                'b':np.array([[0,0,20,20,.95]])}
        r = metrics(pred,gt,{k:(0,(1,1,0,0)) for k in gt})
        self.assertEqual((r['tp'],r['fp'],r['ap50'],r['ap75']),(1,2,.5,.5))
        self.assertEqual(r['recall_counts_by_short_side_lt10_10to32_ge32'][1],[1,1])

    def test_no_detections(self):
        gt = {'a':np.array([[0,0,20,20]])}
        r = metrics({'a':np.empty((0,5))},gt,{'a':(0,(1,1,0,0))})
        self.assertEqual(r['ap50'],0.)
        self.assertEqual(r['recall'],0.)
