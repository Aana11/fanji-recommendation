"""Boundary tests for the prototype. No real user data or model weights needed."""
from types import SimpleNamespace
import unittest
import numpy as np
from fanji_rec.serving.server import make_http_handler

class SeriesBoundaryTest(unittest.TestCase):
    def setUp(self):
        n=620
        keys=[str(i) for i in range(n)]
        # Every older continuation points to a canonical entry not in the 600-item model input.
        for i in range(600,610,2): keys[i+1]=keys[i]
        groups={}
        for i,key in enumerate(keys): groups.setdefault(key,[]).append(i)
        public=np.ones(n,dtype=bool);public[619]=False
        self.catalog=SimpleNamespace(id_to_idx={i+1:i for i in range(n)},idx_to_series=keys,
            series_to_indices=groups,non_nsfw_mask=public,subjects=[SimpleNamespace(nsfw=(i==619)) for i in range(n)])
        self.handler=make_http_handler(None)
        self.recent=[dict(subjectId=i+1,status=2,rating=8,updatedAt=1800000000-i) for i in range(600)]
    def resolve(self, rows):
        err, out=self.handler._resolve_input_history(None,{"collections":rows},SimpleNamespace(catalog=self.catalog))
        self.assertIsNone(err)
        return out
    def test_omitted_entered_series_but_not_wish_private_or_invalid(self):
        old=[dict(subjectId=602,status=2,rating=9,updatedAt=1),
             dict(subjectId=604,status=1,rating=0,updatedAt=2),
             dict(subjectId=606,status=2,rating=9,updatedAt=3,private=True),
             dict(subjectId=608,status=2,rating=9,updatedAt=4),
             dict(subjectId=608,status=1,rating=0,updatedAt=5),
             dict(subjectId=610,status=99,rating=9,updatedAt=6),
             dict(subjectId=620,status=2,rating=9,updatedAt=7)]
        h,ts,stats,_,eligible=self.resolve(self.recent+old)
        self.assertEqual(len(h),600)
        self.assertEqual(len(ts),600)
        self.assertFalse(eligible[600]);self.assertFalse(eligible[601])
        self.assertTrue(eligible[602]);self.assertFalse(eligible[603]) # wish keeps other series entry per old policy
        self.assertTrue(eligible[604]);self.assertTrue(eligible[605]) # private ignored
        self.assertTrue(eligible[606]);self.assertFalse(eligible[607]) # latest wish wins
        self.assertTrue(eligible[608]);self.assertTrue(eligible[609]) # invalid status
        self.assertFalse(eligible[619]) # NSFW
    def test_below_cap_unchanged(self):
        h,ts,_,_,eligible=self.resolve(self.recent[:20])
        self.assertEqual(len(h),20)
        np.testing.assert_array_equal(eligible,self.catalog.non_nsfw_mask)
    def test_all_entered_statuses_and_no_timestamps(self):
        for status in (2,3,4,5):
            old=dict(subjectId=602,status=status,rating=0)
            a=[{k:v for k,v in item.items() if k!="updatedAt"} for item in self.recent]
            h,_,_,_,mask=self.resolve(a+[old])
            self.assertEqual(len(h),600); self.assertFalse(mask[600]);self.assertFalse(mask[601])
if __name__=="__main__":unittest.main()
