import unittest
import numpy as np
from function_null import Lattice,FunctionNull,SECTORS
from sector_adiabatic import compare_global,hamiltonian,sector_spectra
from square_probe import Patch

td=lambda a,b:.5*np.abs(np.linalg.eigvalsh(a-b)).sum()


class FunctionNullTests(unittest.TestCase):
    def test_lattice_matches_patch_and_sector_dimensions(self):
        for L in [2,3]:
            lat=Lattice(L);p=Patch(L,L,je=.35,jb=2.);I=np.eye(lat.d)
            np.testing.assert_array_equal(lat.electric,p.electric)
            np.testing.assert_allclose(lat.apply(I,1.7),hamiltonian(p,1.7).toarray(),atol=1e-13)
            B,_,_=sector_spectra(p,[1.])
            self.assertEqual(lat.sector_dims(),{s:float(B[s].shape[1]) for s in SECTORS})
            P=sum(lat.project(s,I) for s in SECTORS);np.testing.assert_allclose(P,I,atol=1e-13)

    def test_exact_traces_converge_to_sector_null(self):
        # Probes = identity (exact traces): only the KPM smoothing error remains.
        lat=Lattice(3);_,rho,_=compare_global(3,.35,2.,1.8,2.);I=np.eye(lat.d)
        e,v=np.linalg.eigh(lat.apply(I,2.))
        fn=FunctionNull(lat,2.,1.8,M=1000,grid=10000,probes=I,log=lambda *x:None)
        rf=sum(lat.project(s,(v*fn.g(s,e))@v.T) for s in fn.E0);rf/=np.trace(rf)
        self.assertLess(td(rf,rho),.002)

    def test_deflated_stochastic_sampler_matches_sector_null(self):
        lat=Lattice(3);_,rho,_=compare_global(3,.35,2.,1.8,2.)
        fn=FunctionNull(lat,2.,1.8,M=1000,grid=10000,probes=np.random.default_rng(3).normal(size=(lat.d,32)),
                        deflate=10,log=lambda *x:None)
        S=fn.sqrt_apply(np.eye(lat.d));rc=S@S.T;rc/=np.trace(rc)
        self.assertLess(td(rc,rho),.005)


if __name__=='__main__':
    unittest.main()
