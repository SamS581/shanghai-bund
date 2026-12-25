"""Synthetic numerical checks for the candidate 1121 training gates.
Run: python -m unittest discover -s quality-pilot-387 -p test_north_multiview_gate_1121.py
No real source/holdout imagery is required."""
import unittest
import numpy as np
from north_multiview_gate_1121 import (valid_source_taps, bracketed_middles,
                                      choose_qualified_source)

class TestSourceGate(unittest.TestCase):
    def test_wide_outlier_does_not_count(self):
        # The apparent 20m span belongs solely to an inconsistent source.
        c=np.repeat(np.array([.25,.25,.25,.9],np.float32)[:,None,None,None],3,-1)
        w=np.ones((4,1,1),np.float32)
        _,_,keep,_,_=choose_qualified_source(c,w,[0,1,2,20])
        self.assertFalse(bool(keep[0,0]))
    def test_independent_three_sources_choose_actual_middle(self):
        colors=np.repeat(np.array([.20,.23,.22],np.float32)[:,None,None,None],3,-1)
        w=np.array([10.,1.,9.],np.float32)[:,None,None]
        idx,rgb,keep,n,primary=choose_qualified_source(colors,w,[0,6,12])
        self.assertTrue(bool(keep[0,0]))
        self.assertEqual(int(idx[0,0]),1)
        np.testing.assert_allclose(rgb[0,0],colors[1,0,0])
        self.assertEqual(int(n[0,0]),3)
        self.assertEqual(primary,1)
    def test_exact_spacing_and_duplicate_station(self):
        mask=np.ones((4,1,1),bool)
        mid,_,_=bracketed_middles(mask,[0,0,5,10])
        np.testing.assert_array_equal(mid[:,0,0],[False,False,True,False])
    def test_actual_anchor_rechecks_and_falls_back(self):
        colors=np.repeat(np.array([.61,.39,.50,.50],np.float32)[:,None,None,None],3,-1)
        w=np.array([1,10,5,1],np.float32)[:,None,None]
        idx,rgb,keep,n,primary=choose_qualified_source(colors,w,[0,6,12,18])
        self.assertTrue(bool(keep[0,0]))
        self.assertEqual(primary,1)
        self.assertEqual(int(idx[0,0]),2)
        np.testing.assert_allclose(rgb[0,0],colors[2,0,0])
    def test_nan_source_and_empty(self):
        colors=np.repeat(np.array([.3,np.nan,.3],np.float32)[:,None,None,None],3,-1)
        w=np.ones((3,1,1),np.float32)
        _,_,keep,_,_=choose_qualified_source(colors,w,[0,5,10])
        self.assertFalse(bool(keep[0,0]))
        _,_,keep,_,_=choose_qualified_source(colors,0*w,[0,5,10])
        self.assertFalse(bool(keep[0,0]))
    def test_bilinear_surface_taps(self):
        obj=np.full((3,3),7,np.int32);dep=np.full((3,3),100.,np.float32)
        alpha=np.full((3,3),255,np.uint8)
        uv=np.array([[1.,1.],[2.75,2.75],[np.nan,1.]])
        dist=np.array([100.,100.,100.])
        good=valid_source_taps(uv,obj,dep,alpha,7,dist)
        np.testing.assert_array_equal(good,[True,False,False])
        obj[1,1]=8
        self.assertFalse(bool(valid_source_taps(uv,obj,dep,alpha,7,dist)[0]))
        obj[1,1]=7;dep[0,1]=80.
        self.assertFalse(bool(valid_source_taps(uv,obj,dep,alpha,7,dist)[0]))
        dep[0,1]=100.;alpha[1,0]=15
        self.assertFalse(bool(valid_source_taps(uv,obj,dep,alpha,7,dist)[0]))

if __name__=="__main__":
    unittest.main()
