import json,tempfile,unittest
from pathlib import Path
import numpy as np
from history_tpq import parser,run,vectors,schedule,time_at,observables,merge,load
from evolving_null import Model,exact_readout
from thermal_estimators import evolve
from square_probe import Patch


class HistoryTPQTests(unittest.TestCase):
    def test_exact_decomposition_matches_dense_density_matrix(self):
        # Columns v_k sqrt(w_k) decompose the Gibbs state exactly, so the TPQ
        # ratio estimator must equal the dense density-matrix answer.
        args=parser().parse_args(['--size','2','--hubble','.2','--reference-hubble','0','--tau','2','--outdir','unused'])
        m=Model(2,args.je,args.jb);p=m.p;e,v=m.spectrum(1.)
        w=np.exp(-(e-e.min())/args.temperature);w/=w.sum();field=v*np.sqrt(w)
        rec=vectors(p,field,args);rho=m.gibbs(1.,args.temperature);eye=np.eye(p.d,dtype=complex)
        probe=next(x for x in p.probes if x[0]==args.probe)
        for name,q,h0 in schedule(args):
            tc=time_at(args.a_end,h0,q);t0=tc-args.tau/2
            u=evolve(p,evolve(p,eye,0,t0,h0,q,args.dt),t0,tc,h0,q,args.dt)  # same segmentation as the driver
            r=u@rho@u.conj().T
            dense=[np.trace(r@np.column_stack([p.pauli(c,*o[1:]) for c in eye.T])).real for o in observables(p)]
            np.testing.assert_allclose(rec[f'{name}/obs'].sum(0)/rec['norm'].sum(),dense,atol=1e-10)
            hf=Patch(2,2,je=p.je,jb=p.jb/args.a_end**2).dense_h()
            self.assertAlmostEqual(rec[f'{name}/energy'].sum()/rec['norm'].sum(),np.trace(r@hf).real,places=9)
            u0=evolve(p,eye,0,t0,h0,q,args.dt)
            ex=exact_readout(p,u0@rho@u0.conj().T,t0,t0+args.tau,h0,q,args.dt,args.gap,args.coupling,probe)
            up,down=rec[f'{name}/during'].sum(0)/rec['norm'].sum()
            self.assertAlmostEqual(up,ex['P_up'],places=10);self.assertAlmostEqual(down,ex['P_down'],places=10)

    def test_resume_reproduces_uninterrupted_run(self):
        with tempfile.TemporaryDirectory() as d:
            base=['--size','2','--tpq','8','--batch','2','--tau','2','--bootstrap','50']
            a=run(parser().parse_args(base+['--outdir',f'{d}/a']))
            run(parser().parse_args(base+['--outdir',f'{d}/b']))
            for f in sorted(Path(f'{d}/b').glob('batch_*.npz'))[1:]:f.unlink()
            b=run(parser().parse_args(base+['--outdir',f'{d}/b']))
            self.assertEqual(json.dumps(a['results']),json.dumps(b['results']))
            with self.assertRaises(SystemExit):
                run(parser().parse_args(base+['--seed','5','--outdir',f'{d}/a']))

    def test_merge_concatenates_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            base=['--size','2','--tpq','4','--batch','2','--tau','2','--bootstrap','20']
            run(parser().parse_args(base+['--seed','1','--outdir',f'{d}/a']))
            run(parser().parse_args(base+['--seed','2','--outdir',f'{d}/b']))
            m=merge([f'{d}/a',f'{d}/b'],f'{d}/m')
            self.assertEqual(m['vectors'],8)
            np.testing.assert_array_equal(load(f'{d}/a')['norm'],np.load(f'{d}/a/batch_0000.npz')['norm'].tolist()+np.load(f'{d}/a/batch_0001.npz')['norm'].tolist())
            run(parser().parse_args(base+['--seed','3','--gap','1','--outdir',f'{d}/c']))
            with self.assertRaises(SystemExit):merge([f'{d}/a',f'{d}/c'],f'{d}/m2')
            with self.assertRaises(SystemExit):merge([f'{d}/a',f'{d}/a'],f'{d}/m3')


if __name__=='__main__':
    unittest.main()
