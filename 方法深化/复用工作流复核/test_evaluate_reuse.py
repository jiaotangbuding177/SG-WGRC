import unittest
from evaluate_reuse import score

R=[{"id":"a","component_id":"1","status":"observed","workflow_id":"w"},
   {"id":"b","component_id":"2","status":"observed","workflow_id":"w"},
   {"id":"c","component_id":"3","status":"observed","workflow_id":None},
   {"id":"d","component_id":"1","status":"observed","workflow_id":"w"},
   {"id":"e","component_id":"4","status":"uncertain","workflow_id":None}]
def pred(*g):return {"groups":[{"members":v} for v in g]}
class TestReuse(unittest.TestCase):
    def test_perfect(self):
        r=score(R,pred(["a","b","d"]))
        self.assertEqual((r["TP"],r["FP"],r["FN"],r["TN"]),(2,0,0,3))
        self.assertEqual(r["precision"],1)
        self.assertEqual(r["recall"],1)
    def test_abstain(self):
        r=score(R,pred())
        self.assertEqual((r["TP"],r["FP"],r["FN"],r["TN"]),(0,0,2,3))
        self.assertEqual(r["recall"],0)
    def test_background_wrongly_merged(self):
        r=score(R,pred(["a","b","c","d","e"]))
        self.assertEqual((r["TP"],r["FP"],r["FN"],r["TN"]),(2,3,0,0))
    def test_bad_input(self):
        for p in (pred(["a","z"]),pred(["a"],["a","b"])):
            with self.assertRaises(ValueError):score(R,p)
    def test_same_material_cross_component(self):
        # Two components processed the same business material; not a reuse pair.
        r=[x|{"case_family_id":"same"} if x["id"] in {"a","b"} else x for x in R]
        s=score(r,pred(["a","b","d"]))
        self.assertEqual((s["TP"],s["reference_positive_pairs"],s["eligible_pairs"]),(1,1,4))
if __name__=="__main__":unittest.main()
