import argparse,unittest
import numpy as np
from matrix_free import FreePatch,make_patch
from square_probe import Patch
from thermal_estimators import evolve,tpq
from history_tpq import observables,expectations


class MatrixFreeTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(5)

    def states(self,d):
        r=self.rng
        return [r.normal(size=d)+1j*r.normal(size=d),r.normal(size=(d,3))+1j*r.normal(size=(d,3)),
                r.normal(size=(d,2,2))+1j*r.normal(size=(d,2,2)),r.normal(size=(d,2))]

    def test_bitwise_identical_primitives(self):
        for nx,ny in [(2,2),(3,2),(3,3)]:
            p=Patch(nx,ny,je=.35,jb=.9);f=FreePatch(nx,ny,je=.35,jb=.9,low_bits=0,backend='numpy');g=FreePatch(nx,ny,je=.35,jb=.9)
            np.testing.assert_array_equal(f.electric,p.electric)
            self.assertEqual((f.probes,f.observables,f.center),(p.probes,p.observables,p.center))
            ops=observables(p)+list(p.probes)+[('XYZ',0b101,0b110)]
            for psi in self.states(p.d):
                np.testing.assert_array_equal(f.h_action(.3,psi,.2),p.h_action(.3,psi,.2))
                np.testing.assert_array_equal(f.magnetic(psi,.17),p.magnetic(psi,.17))
                for o in ops:np.testing.assert_array_equal(f.pauli(psi,*o[1:]),p.pauli(psi,*o[1:]))
                np.testing.assert_allclose(g.h_action(.3,psi,.2),p.h_action(.3,psi,.2),rtol=0,atol=1e-13)
                np.testing.assert_allclose(g.magnetic(psi,.17),p.magnetic(psi,.17),rtol=0,atol=1e-13)
            x=self.states(p.d)[2];v=x[:,::-1,:]     # non-contiguous view, as evolve passes it
            np.testing.assert_array_equal(f.pauli(v,*p.probes[0][1:]),p.pauli(v,*p.probes[0][1:]))
            before=x.copy();f.magnetic(x,.3);g.magnetic(x,.3);g.h_action(0,x,0);f.pauli(x,3,1);np.testing.assert_array_equal(x,before)

    def test_evolution_detector_and_tpq_match(self):
        p=Patch(3,3,je=.35,jb=2.);f=FreePatch(3,3,je=.35,jb=2.,low_bits=0,backend='numpy');g=FreePatch(3,3,je=.35,jb=2.)
        a=evolve(p,np.eye(p.d,4)+0j,0,2.,.2,1.5,.04,2.8,.08,p.probes[0],0);b=evolve(g,np.eye(p.d,4)+0j,0,2.,.2,1.5,.04,2.8,.08,g.probes[0],0)
        np.testing.assert_allclose(b,a,rtol=0,atol=1e-12)
        r1=tpq(p,.5,3,np.random.default_rng(1));r2=tpq(f,.5,3,np.random.default_rng(1))
        np.testing.assert_allclose(r2,r1,rtol=1e-13,atol=1e-15)
        a=evolve(p,r1,0,1.,.2,1.5,.04);b=evolve(f,r1,0,1.,.2,1.5,.04);np.testing.assert_array_equal(a,b)
        a=evolve(p,r1,0,1.,.2,1.5,.04,2.8,.08,p.probes[0],1);b=evolve(f,r1,0,1.,.2,1.5,.04,2.8,.08,f.probes[0],1)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(expectations(f,r1,observables(f)),expectations(p,r1,observables(p)))

    def test_history_driver_records_identical(self):
        import history_tpq
        args=argparse.Namespace(a_end=1.3,hubble=.3,reference_hubble=.2,histories=['matter','radiation'],
                                tau=1.,gap=2.8,coupling=.08,probe='plaquette',dt=.05)
        p=Patch(2,2,je=.35,jb=2.);f=FreePatch(2,2,je=.35,jb=2.,low_bits=0,backend='numpy')
        field=tpq(p,.5,2,np.random.default_rng(2))
        a=history_tpq.vectors(p,field,args);b=history_tpq.vectors(f,field,args)
        self.assertEqual(set(a),set(b))
        for k in a:np.testing.assert_array_equal(a[k],b[k])
        g=FreePatch(2,2,je=.35,jb=2.,backend='numba');c=history_tpq.vectors(g,field,args)   # fused path
        for k in a:np.testing.assert_allclose(c[k],a[k],rtol=1e-11,atol=1e-13)

    def test_make_patch_threshold(self):
        self.assertIsInstance(make_patch(3,3),Patch);self.assertIsInstance(make_patch(3,3,matrix_free=True),FreePatch)


if __name__=='__main__':
    unittest.main()
