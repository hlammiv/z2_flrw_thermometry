import unittest
import numpy as np
from cosmology_scan import cosmic_time,scale,thermodynamics,evolve
from square_probe import Patch

class CosmologyChecks(unittest.TestCase):
    def test_histories_and_initial_hubble_match(self):
        for q in [0.,1.5,2.]:
            for a in [1.,1.5,3.]:
                self.assertAlmostEqual(scale(cosmic_time(a,.2,q),.2,q),a,places=12)
            derivative=(scale(1e-6,.2,q)-scale(0,.2,q))/1e-6
            self.assertAlmostEqual(derivative,.2,places=6)

    def test_canonical_derivative_and_entropy(self):
        e=np.linalg.eigvalsh(Patch(2,2,jb=2.).dense_h());t=1.8;eps=1e-4
        p,en,s,cv=thermodynamics(e,t)
        numeric=(thermodynamics(e,t+eps)[1]-thermodynamics(e,t-eps)[1])/(2*eps)
        self.assertAlmostEqual(cv,numeric,places=6)
        self.assertAlmostEqual(p.sum(),1.)
        self.assertGreater(s,0.)

    def test_mixed_state_evolution_preserves_spectrum(self):
        p=Patch(2,2,jb=2.);initial=p.initial('thermal')
        final=evolve(p,initial.copy(),0,1,.2,1.5,.02)
        np.testing.assert_allclose(np.linalg.svd(initial,compute_uv=False),
                                   np.linalg.svd(final,compute_uv=False),atol=1e-12)

if __name__=='__main__':unittest.main()
