import unittest
from types import SimpleNamespace as NS
import numpy as np
import torch
from protect_qat import attainable_common, compare_from_masks, count_change, intersect_teachers, protection_loss, retained_unique_anchors


class TestProtection(unittest.TestCase):
    def test_bank_requires_identical_target_anchor_class(self):
        self.assertEqual(intersect_teachers([
            {(0,2,4):.5,(1,2,4):.4},
            {(0,2,4):.6,(1,2,4):.7},
            {(0,2,4):.7,(1,3,4):.8}]),{(0,2,4):.5})

    def test_loss_only_for_below_floor_selected_anchor(self):
        logits=torch.tensor([[[0.,0.,0.],[-2.,0.,2.]]],requires_grad=True)
        loss=protection_loss(logits,[(0,0,1,.5),(1,2,1,.5)])
        self.assertAlmostEqual(float(loss.detach()),1.805,places=5)
        loss.backward()
        self.assertLess(float(logits.grad[0,1,0]),0)
        logits.grad[0,1,0]=0.
        self.assertEqual(int(torch.count_nonzero(logits.grad)),0)
        self.assertEqual(float(protection_loss(logits,[])),0.)

    def test_unsplit_ties_use_exact_common_value(self):
        self.assertEqual(attainable_common([[0,2,4,5],[0,2,3,6],[0,2,4,7]],5),2)
        with self.assertRaises(ValueError):
            attainable_common([[0,2],[0,1]],2)

    def test_retained_unique_non_small_anchors_only(self):
        # Raw xywh plus two class scores. Anchor 1 clears threshold but was
        # removed by NMS; anchor 2 is kept but stands for a small annotation.
        z=torch.tensor([[[10.,10.,50.],[10.,10.,50.],[8.,8.,4.],[8.,8.,4.],
                         [.60,.40,.05],[.05,.05,.85]]])
        ground=[NS(box=(6.,6.,14.,14.),class_id=0,small=False),
                NS(box=(48.,48.,52.,52.),class_id=1,small=True)]
        kept=np.array([[6.,6.,14.,14.,.60,0.],[48.,48.,52.,52.,.85,1.]])
        h=NS(screen=NS(decode=lambda *_:kept),
             r=NS(outcome=lambda *_:(np.array([True, True]), None),
                  fit=NS(raw_edges=lambda *_:None), small=lambda t:t.small))
        bank=retained_unique_anchors(h,z,(1.,0.,0.,100,100),ground)
        self.assertEqual(set(bank),{(0,0,0)})
        self.assertAlmostEqual(bank[(0,0,0)],.60,places=6)
        # If the same retained row could have come from either identical
        # anchor, the data no longer identify which anchor to protect.
        z[0,:,1]=z[0,:,0]
        self.assertEqual(retained_unique_anchors(h,z,(1.,0.,0.,100,100),ground),{})

    def test_factorial_interaction_and_target_swaps(self):
        m={(7,'ordinary_qat'):[False,True,True],(7,'ordinary_protected'):[False,True,True],
           (7,'diagnostic_rank_qat'):[True,False,True],(7,'diagnostic_protected'):[True,True,True]}
        small=np.array([True,False,False])
        x=compare_from_masks({k: np.asarray(v) for k,v in m.items()},[7],small,~small)['7']
        self.assertEqual(x['diagnostic_vs_ordinary']['all'],dict(gained=1,lost=1,net=0))
        self.assertEqual(x['interaction_net']['non_small'],1)
        self.assertEqual(x['protected_diagnostic_vs_ordinary']['stable_non_small']['net'],0)


if __name__=='__main__':
    unittest.main()