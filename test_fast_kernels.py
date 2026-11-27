import unittest
import numpy as np
from matrix_free import FreePatch
from square_probe import Patch
from thermal_estimators import evolve,tpq
from history_tpq import observables
from function_null import Lattice,SECTORS


class FastKernelTests(unittest.TestCase):
    def test_numba_backend_bitwise_identical_to_patch(self):
        rng=np.random.default_rng(3)
        for nx,ny in [(2,2),(3,2),(3,3)]:
            p=Patch(nx,ny,je=.35,jb=.9);f=FreePatch(nx,ny,je=.35,jb=.9,backend='numba')
            ops=observables(p)+list(p.probes)+[('XYZ',0b101,0b110)]
            for shape in [(p.d,),(p.d,3),(p.d,2,2)]:
                for psi in [rng.normal(size=shape)+1j*rng.normal(size=shape),rng.normal(size=shape)]:
                    np.testing.assert_array_equal(f.h_action(.3,psi,.2),p.h_action(.3,psi,.2))
                    np.testing.assert_array_equal(f.magnetic(psi,.17),p.magnetic(psi,.17))
                    for o in ops:np.testing.assert_array_equal(f.pauli(psi,*o[1:]),p.pauli(psi,*o[1:]))
            x=rng.normal(size=(p.d,2,2))+0j;v=x[:,::-1,:];before=x.copy()
            np.testing.assert_array_equal(f.pauli(v,*p.probes[0][1:]),p.pauli(v,*p.probes[0][1:]))
            f.magnetic(x,.3);f.h_action(0,x,0);np.testing.assert_array_equal(x,before)

    def test_kernel_variants_agree(self):
        import fast_kernels as fk
        rng=np.random.default_rng(4);n=9;d=1<<n;e=rng.normal(size=d)
        for m in [1,2,4]:
            z=rng.normal(size=(d,m))+1j*rng.normal(size=(d,m));c,s=np.cos(.3),np.sin(.3);ref=fk.magnetic(z.copy(),c,1j*s,n)
            for B in [1,3,5,9]:
                y=z.copy();fk.magnetic_real_blocked(y.view(np.float64),c,s,n,B);np.testing.assert_array_equal(y,ref)
                y=z.copy();fk.magnetic_blocked(y,c,1j*s,n,B);np.testing.assert_array_equal(y,ref)
            for r in [z,z.real.copy()]:
                ref=fk.h_apply(r,e,.7,n)
                np.testing.assert_array_equal(fk.h_apply_contig(r,e,.7,n),ref)
                np.testing.assert_array_equal(fk.h_apply_blocked(r,e,.7,n,4),ref)
                np.testing.assert_array_equal(fk.field_sum_blocked(r,n,4),fk.field_sum(r,n))

    def test_evolution_and_tpq_identical(self):
        p=Patch(3,3,je=.35,jb=2.);f=FreePatch(3,3,je=.35,jb=2.,backend='numba')
        r=tpq(p,.5,2,np.random.default_rng(1));np.testing.assert_allclose(tpq(f,.5,2,np.random.default_rng(1)),r,rtol=0,atol=1e-15)
        np.testing.assert_array_equal(evolve(f,r,0,1.,.2,1.5,.04,2.8,.08,f.probes[0],1,fused=False),evolve(p,r,0,1.,.2,1.5,.04,2.8,.08,p.probes[0],1))

    def test_fused_evolution_matches_unfused(self):
        f=FreePatch(3,3,je=.35,jb=2.,backend='numba');r=tpq(f,.5,2,np.random.default_rng(5))
        for probe in f.probes:          # plaquette (commuting, merged layers) and electric (not)
            for init in [0,1]:
                a=evolve(f,r,0,1.3,.2,1.5,.04,2.8,.08,probe,init,fused=False);b=evolve(f,r,0,1.3,.2,1.5,.04,2.8,.08,probe,init,fused=True)
                np.testing.assert_allclose(b,a,rtol=0,atol=1e-12)
        np.testing.assert_allclose(evolve(f,r,0,1.3,.2,1.5,.04,fused=True),evolve(f,r,0,1.3,.2,1.5,.04,fused=False),rtol=0,atol=1e-12)
        p=Patch(3,3,je=.35,jb=2.)   # Patch keeps the original (unfused) path
        np.testing.assert_array_equal(evolve(p,r,0,1.,.2,1.5,.04),evolve(f,r,0,1.,.2,1.5,.04,fused=False))

    def test_lattice_apply_and_projectors_match_numpy_backend(self):
        a=Lattice(3);b=Lattice.__new__(Lattice);b.__dict__.update(a.__dict__);b.backend='numpy';b.k=0
        v=np.random.default_rng(2).normal(size=(a.d,3))
        np.testing.assert_array_equal(a.apply(v,1.7),b.apply(v,1.7))
        for s in SECTORS:np.testing.assert_array_equal(a.project(s,v),b.project(s,v))


if __name__=='__main__':
    unittest.main()
