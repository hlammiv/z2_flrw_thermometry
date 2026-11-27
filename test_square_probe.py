import unittest
import numpy as np
from scipy.linalg import expm
from square_probe import Patch

class SquarePatchChecks(unittest.TestCase):
    def test_two_dimensional_geometry(self):
        p=Patch(3,3);g=p.validate_geometry()
        self.assertEqual((g['links'],g['vertices'],g['physical_qubits']),(24,16,9))
        neighbors={a[0] if a[1]==4 else a[1] for a in p.adj if len(a)==2 and 4 in a}
        self.assertEqual(neighbors,{1,3,5,7})
        # Multiplying four plaquettes cancels internal links, leaving perimeter eight.
        area={0,1,3,4}
        self.assertEqual(sum(len(area.intersection(a))%2 for a in p.adj),8)

    def test_2x2_explicit_hamiltonian(self):
        p=Patch(2,2)
        z=p.z
        expected=-.35*(2*z.sum(axis=0)+z[0]*z[1]+z[0]*z[2]+z[1]*z[3]+z[2]*z[3])
        np.testing.assert_allclose(p.electric,expected,atol=1e-14)
        np.testing.assert_allclose(p.dense_h(),p.dense_h().conj().T,atol=1e-14)

    def test_field_step_convergence(self):
        p=Patch(2,2);psi=p.initial('electric')
        exact=expm(-1j*p.dense_h())@psi
        e=[np.linalg.norm(p.field(psi,0,1,0,d)-exact) for d in [.08,.04,.02]]
        self.assertGreater(e[0]/e[1],3.5);self.assertGreater(e[1]/e[2],3.5)

    def test_joint_readout_and_zero_coupling(self):
        p=Patch(2,2);rng=np.random.default_rng(1);field=p.initial('thermal')
        out=p.joint(field,0,1,.01,.02,2.8,0.,p.probes[0],0)
        self.assertLess(np.sum(abs(out[:,1,:])**2),1e-20)
        for obs in p.observables:
            pp=p.pauli(p.pauli(field,*obs[1:]),*obs[1:])
            np.testing.assert_allclose(pp,field,atol=1e-14)
            c,m,exact=p.readout(out,obs,100000,rng)
            self.assertEqual(c.sum(),100000)
            self.assertLess(abs(m-exact),.025)

if __name__=='__main__':unittest.main()
