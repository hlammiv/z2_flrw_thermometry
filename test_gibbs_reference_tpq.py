import unittest
import numpy as np
from scipy.linalg import expm
from gibbs_reference_tpq import parser,vectors,frozen
from history_tpq import observables
from evolving_null import exact_readout


class GibbsReferenceTests(unittest.TestCase):
    def test_tpq_reference_matches_dense_gibbs_on_frozen_hamiltonian(self):
        # Statistical: 3000 TPQ vectors on 2x2 (d = 16) agree with the dense
        # Gibbs state of H(a_end) to ~1%; tolerances are several standard errors.
        args=parser().parse_args(['--size','2','--tau','2','--temperatures','1','1.8','--outdir','x'])
        p=frozen(args);rng=np.random.default_rng(3);rec=vectors(p,rng.bit_generator.state,3000,args)
        H=p.dense_h();probe=next(x for x in p.probes if x[0]==args.probe);eye=np.eye(p.d,dtype=complex)
        for T in args.temperatures:
            k=f'T{T:g}';rho=expm(-H/T);rho/=np.trace(rho);w=rec[k+'/norm'].sum()
            ex=exact_readout(p,rho,0,args.tau,0,1.5,args.dt,args.gap,args.coupling,probe)
            up,down=rec[k+'/stopped'].sum(0)/w
            self.assertAlmostEqual(rec[k+'/energy'].sum()/w,np.trace(rho@H).real,delta=.05)
            self.assertAlmostEqual(up/ex['P_up'],1,delta=.05);self.assertAlmostEqual(down/ex['P_down'],1,delta=.05)
            dense=[np.trace(rho@np.column_stack([p.pauli(c,*o[1:]) for c in eye.T])).real for o in observables(p)]
            np.testing.assert_allclose(rec[k+'/obs'].sum(0)/w,dense,atol=.03)


if __name__=='__main__':
    unittest.main()
