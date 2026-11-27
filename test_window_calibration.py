import unittest
import numpy as np
from scipy.integrate import quad
from square_probe import Patch
from thermal_estimators import evolve
from window_calibration import window_transform,kernels,prediction

class WindowCalibrationChecks(unittest.TestCase):
    def test_filter_against_quadrature_at_resonances(self):
        tau=3.
        for omega in [0.,2*np.pi/tau,-2*np.pi/tau,.37,8.]:
            f=lambda t:np.sin(np.pi*t/tau)**2*np.exp(1j*omega*t)
            actual=quad(lambda t:f(t).real,0,tau,epsabs=1e-12)[0]+1j*quad(lambda t:f(t).imag,0,tau,epsabs=1e-12)[0]
            self.assertAlmostEqual(abs(actual-window_transform(omega,tau)),0.,places=11)

    def test_weak_coupling_against_joint_evolution(self):
        p=Patch(2,2,jb=2.);e,v=np.linalg.eigh(p.dense_h());beta=1/1.8
        pop=np.exp(-beta*(e-e.min()));pop/=pop.sum();initial=v*np.sqrt(pop)
        k=kernels(p,e,v,p.probes[1],2.8,2.)
        pr=prediction(e,k,beta,.002)
        actual=[]
        for s in [0,1]:
            state=evolve(p,initial,0,2.,0.,1.5,.002,2.8,.002,p.probes[1],s)
            actual.append(np.sum(abs(state[:,1-s,:])**2))
        np.testing.assert_allclose(actual,pr,rtol=2e-5,atol=1e-12)

if __name__=='__main__':unittest.main()
