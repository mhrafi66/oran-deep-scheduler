from pathlib import Path
import tempfile
import unittest
import numpy as np
from oran_scheduler.utils.repro_trace import digest, Recorder, compare


class TraceTests(unittest.TestCase):
    def test_bit_type_dimensions_and_order(self):
        x=np.array([0.,1.],dtype=np.float32)
        unique=[x,x.astype(np.float64),x.reshape(2,1),[-0.,1.],[0.,1.],(0.,1.)]
        self.assertEqual(len(set(map(digest,unique))),len(unique))
        self.assertNotEqual(digest(x),digest(np.nextafter(x,np.float32(2))))
        self.assertEqual(digest({1:'x','2':'y'}),digest({'2':'y',1:'x'}))
        self.assertNotEqual(digest({'1':0}),digest({1:0}))

    def test_first_difference_and_truncated_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=[Path(d)/s for s in ('a','b')]
            for path,v in [(a,0),(b,1)]:
                with path.open('w') as f:
                    r=Recorder(f)
                    for stage,x in [('binding',0),('action',v),('later',v),('completed',3)]:r.emit(stage,x)
            self.assertTrue(compare(a,a)['passed'])
            self.assertEqual(compare(a,b)['first_difference']['left']['stage'],'action')
            b.write_text('\n'.join(b.read_text().splitlines()[:-1]))
            with self.assertRaises(ValueError):compare(a,b)
