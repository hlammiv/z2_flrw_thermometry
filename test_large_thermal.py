import tempfile
import unittest
from pathlib import Path
import numpy as np
from large_thermal import parser,run
from merge_records import merge
from thermal_estimators import chain_diagnostics

SMALL=['--size','2','--basis','magnetic','--steps','.08','.04','--tpq','8','--chains','4',
       '--draws','4','--burn','50','--thin','5','--bootstrap','50']


def launch(outdir,*extra):
    return run(parser().parse_args(SMALL+['--outdir',str(outdir)]+list(extra)))


def records(outdir):
    return dict(np.load(Path(outdir)/'large_thermal_2x2_magnetic_records.npz'))


class LargeThermalTests(unittest.TestCase):
    def test_resume_reproduces_uninterrupted_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            whole=launch(Path(tmp)/'whole')
            part=Path(tmp)/'part'
            # Stop inside the TPQ batches, then inside the EPoQ batches of the second step.
            for stop in ['1','8']:
                with self.assertRaises(SystemExit):launch(part,'--resume','--stop-after',stop)
                self.assertFalse((part/'large_thermal_2x2_magnetic.json').exists())
            with self.assertRaises(SystemExit):launch(part)  # checkpoint present, no --resume
            with self.assertRaises(SystemExit):launch(part,'--resume','--shots','999')
            resumed=launch(part,'--resume')
            a,b=records(Path(tmp)/'whole'),records(part)
            self.assertEqual(sorted(a),sorted(b))
            for key in a:np.testing.assert_array_equal(a[key],b[key])
            for x,y in zip(whole['rows'],resumed['rows']):
                for key in ['TPQ','TPQ_exact','EPoQ','EPoQ_exact']:
                    np.testing.assert_array_equal(x[key]['estimate'],y[key]['estimate'])
            self.assertFalse((part/'large_thermal_2x2_magnetic_checkpoint.pkl').exists())
            with self.assertRaises(SystemExit):launch(part)  # completed result is not overwritten

    def test_merge_checks_targets_and_keeps_chains(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp);launch(t/'a','--seed','1');launch(t/'b','--seed','2','--chains','6')
            launch(t/'same_seed','--seed','1');launch(t/'other_gap','--seed','3','--gap','2.0')
            launch(t/'other_slices','--seed','4','--slices','8')
            out=merge([t/'a',t/'b'],t/'merged')
            self.assertEqual(out['sampled_pairs'],4*(4+6))
            self.assertEqual(out['rows'][0]['EPoQ']['independent_units'],10)
            self.assertEqual(out['rows'][0]['TPQ']['independent_units'],16)
            ra,rb=records(t/'a'),records(t/'b')
            merged=dict(np.load(t/'merged'/'large_thermal_2x2_magnetic_merged_records.npz'))
            np.testing.assert_array_equal(merged['EPoQ_dt0.04'][:,:4],ra['EPoQ_dt0.04'])
            np.testing.assert_array_equal(merged['EPoQ_dt0.04'][:,4:],rb['EPoQ_dt0.04'])
            for bad in ['same_seed','other_gap','other_slices']:
                with self.assertRaises(SystemExit):merge([t/'a',t/bad],t/('merged_'+bad))

    def test_chain_diagnostics(self):
        rng=np.random.default_rng(3)
        iid=chain_diagnostics(rng.normal(size=(400,8)))
        self.assertLess(abs(iid['split_rhat']-1),.02);self.assertLess(iid['tau_int'],1.5)
        x=np.zeros((400,8))
        for k in range(1,400):x[k]=.9*x[k-1]+rng.normal(size=8)
        self.assertGreater(chain_diagnostics(x)['tau_int'],5)
        shifted=rng.normal(size=(400,8))+3*np.arange(8)
        self.assertGreater(chain_diagnostics(shifted)['split_rhat'],1.5)
        constant=chain_diagnostics(np.zeros((8,4)))
        self.assertIsNone(constant['split_rhat']);self.assertIsNone(constant['tau_int'])
        self.assertIsNone(chain_diagnostics(np.ones((2,4)))['split_rhat'])


if __name__=='__main__':unittest.main()
