import unittest
import numpy as np
from sector_adiabatic import SECTORS,sector_spectra,hamiltonian,compare_global,weights,adiabatic_observables,sample
from square_probe import Patch
from history_tpq import observables,expectations


class SectorAdiabaticTests(unittest.TestCase):
    def test_sectors_reproduce_spectrum_and_give_a_stationary_state(self):
        for L in [2,3]:
            p=Patch(L,L,je=.35,jb=2.);B,maps,spec=sector_spectra(p,[1.,2.])
            full=np.sort(np.linalg.eigvalsh(hamiltonian(p,2.).toarray()))
            sec=np.sort(np.concatenate([np.repeat(spec[2.][s][0],2 if s=='E' else 1) for s in SECTORS]))
            np.testing.assert_allclose(sec,full,atol=1e-12)
            _,rho,_=compare_global(L,.35,2.,1.8,2.);H=hamiltonian(p,2.).toarray()
            self.assertAlmostEqual(np.trace(rho).real,1,places=12)
            self.assertLess(abs(rho@H-H@rho).max(),1e-12)

    def test_exact_observables_and_sampler_match_density_matrix(self):
        p=Patch(3,3,je=.35,jb=2.);B,maps,spec=sector_spectra(p,[1.,2.])
        w=weights({s:spec[1.][s][0] for s in SECTORS},1.8);obs=observables(p)
        exact,energy=adiabatic_observables(p,B,maps,spec,w,obs,2.)
        _,rho,_=compare_global(3,.35,2.,1.8,2.);eye=np.eye(p.d,dtype=complex)
        dense=[np.trace(rho@np.column_stack([p.pauli(c,*o[1:]) for c in eye.T])).real for o in obs]
        np.testing.assert_allclose(exact,dense,atol=1e-12)
        self.assertAlmostEqual(energy,np.trace(rho@hamiltonian(p,2.).toarray()).real,places=10)
        psi=sample(p,B,maps,spec,w,2.,4000,np.random.default_rng(1))
        est=expectations(p,psi,obs).sum(0)/np.sum(abs(psi)**2)
        np.testing.assert_allclose(est,dense,atol=.03)

    def test_slow_ramp_is_closer_to_sector_null_than_global_rank(self):
        # 3x3 matter ramp to a = 2 at h0 = 0.02: dephased state is nearer the
        # sector-resolved null (0.0077) than the global-rank null (0.0102).
        from history_tpq import time_at
        from thermal_estimators import evolve
        dist,rho_sec,m=compare_global(3,.35,2.,1.8,2.);p=m.p;eye=np.eye(p.d,dtype=complex)
        u=evolve(p,eye,0,time_at(2.,.02,1.5),.02,1.5,.04);r=u@m.gibbs(1.,1.8)@u.conj().T
        e,v=m.spectrum(2.);rd=v@np.diag(np.diag(v.conj().T@r@v))@v.conj().T
        td=lambda a,b:.5*np.abs(np.linalg.eigvalsh(a-b)).sum()
        self.assertLess(td(rd,rho_sec),td(rd,m.adiabatic(2.,1.8)))


if __name__=='__main__':
    unittest.main()
