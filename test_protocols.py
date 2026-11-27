import argparse,unittest
import numpy as np
import history_tpq
from square_probe import Patch
from thermal_estimators import tpq


class ProtocolOptionTests(unittest.TestCase):
    def test_stopped_only_matches_full_run_and_keeps_old_config(self):
        base=dict(a_end=1.3,hubble=.3,reference_hubble=.2,histories=['matter','radiation'],tau=1.,gap=2.8,
                  coupling=.08,probe='plaquette',dt=.05)
        p=Patch(2,2,je=.35,jb=2.);field=tpq(p,.5,2,np.random.default_rng(2))
        full=history_tpq.vectors(p,field,argparse.Namespace(**base))            # old-style args: both
        only=history_tpq.vectors(p,field,argparse.Namespace(**base,protocols=['stopped']))
        self.assertTrue(all('/during' not in k for k in only))
        for k in only:np.testing.assert_array_equal(only[k],full[k])
        a=history_tpq.parser().parse_args(['--outdir','x']);self.assertNotIn('protocols',history_tpq.run_config(a))
        a=history_tpq.parser().parse_args(['--outdir','x','--protocols','stopped'])
        self.assertEqual(history_tpq.run_config(a)['protocols'],['stopped'])


if __name__=='__main__':
    unittest.main()
