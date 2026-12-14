import unittest
from src.baseline import normalize, spans, metrics, verify_disjoint, run
class Test(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(normalize('B-Masculine_Coded'),'B-Masculine Coded')
        self.assertEqual(normalize('B-Age Related'),'O')
        with self.assertRaises(ValueError): normalize('B-unknown')
    def test_metrics(self):
        rows=[('1','a',['a','b','c'],['B-Generic He','I-Generic He','O'])]
        self.assertEqual(spans(rows[0][3]),{(0,2,'Generic He')})
        self.assertEqual(metrics(rows,rows[0][3])['exact_span_micro_f1'],1)
    def test_overlap(self):
        with self.assertRaises(AssertionError): verify_disjoint([[('1','a',[],[])],[('1','b',[],[])]])
    def test_fit(self):
        train=[('1','a',['he','works'],['B-Generic He','O']),('2','b',['she','works'],['B-Generic She','O'])]*5
        val=[('3','c',['he','works'],['B-Generic He','O'])]
        self.assertEqual(len(run(train,val)),3)
if __name__=='__main__': unittest.main()
