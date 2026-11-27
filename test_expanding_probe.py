"""Independent checks of gauge encoding, detector signs/filtering, and inference."""
import unittest
import numpy as np
from expanding_probe import (HE, HB, XS, GAPS, gibbs, h, effects, probabilities,
                              fit_balance, fit_gibbs, circuits, direct_reference)

class ProtocolChecks(unittest.TestCase):
    def test_three_plaquette_gauge_embedding(self):
        # Electric eigenbasis on top(0:3), bottom(3:6), vertical(6:10) links.
        edges=[((x,1),(x+1,1)) for x in range(3)]
        edges += [((x,0),(x+1,0)) for x in range(3)]
        edges += [((x,0),(x,1)) for x in range(4)]
        cycles=[{p,p+3,p+6,p+7} for p in range(3)]
        bitstrings=[]
        for state in range(8):
            links=np.zeros(10,dtype=int)
            for p in range(3):
                if (state>>(2-p))&1:
                    for edge in cycles[p]:links[edge]^=1
            bitstrings.append(links)
            for vertex in [(x,y) for x in range(4) for y in range(2)]:
                self.assertEqual(sum(links[j] for j,e in enumerate(edges) if vertex in e)%2,0)
        actual_e=np.diag([-.35*np.sum(1-2*b) for b in bitstrings])
        np.testing.assert_allclose(actual_e,HE,atol=1e-14)
        actual_b=np.zeros((8,8))
        for n,b in enumerate(bitstrings):
            for cycle in cycles:
                flipped=b.copy()
                for j in cycle:flipped[j]^=1
                m=next(m for m,x in enumerate(bitstrings) if np.array_equal(x,flipped))
                actual_b[m,n]-=.7
        np.testing.assert_allclose(actual_b,HB,atol=1e-14)

    def test_profile_likelihood_recovers_known_temperature(self):
        beta=.7;n=1_000_000
        down=np.array([.01,.02,.03,.04,.05,.06])
        p=np.column_stack([down*np.exp(-beta*GAPS),down])
        b,d,_=fit_balance(n*p,n)
        self.assertLess(abs(b-beta),2e-5)
        self.assertLess(d,1e-5)
        counts=np.round(n*p);counts[0]=0
        b,d,pfit=fit_balance(counts,n)
        self.assertTrue(np.isfinite(b) and np.isfinite(d))
        self.assertTrue(np.all((pfit>=0)&(pfit<=1)))

    def test_finite_gibbs_fit_recovers_temperature(self):
        e=effects(circuits(0,8,0,lambdas=[.01]))
        p=probabilities(e,gibbs(h(0,0),.7))
        b,d,_=fit_gibbs(1e6*p,1e6,e,h(0,0))
        self.assertLess(abs(b-.7),2e-5)
        self.assertLess(d,1e-5)

    def test_finite_filter_against_independent_ode(self):
        duration=8.;gap=2.8;lam=1e-4
        e,v=np.linalg.eigh(h(0,0));a=v.conj().T@XS[0]@v
        pn=np.exp(-.7*e);pn/=pn.sum()
        delta=e[:,None]-e[None,:]
        def j(w):return duration*np.exp(.5j*w*duration)*np.sinc(w*duration/(2*np.pi))
        def f(w):return .5*j(w)-.25*(j(w+2*np.pi/duration)+j(w-2*np.pi/duration))
        weights=abs(a)**2*pn[None,:]
        perturbative=lam**2*np.array([np.sum(weights*abs(f(delta+gap))**2),
                                      np.sum(weights*abs(f(delta-gap))**2)])
        u=direct_reference(0,duration,0,gap,XS[0],lam,'hann')[None,:,:]
        measured=probabilities(effects(u),gibbs(h(0,0),.7))[0]
        np.testing.assert_allclose(measured,perturbative,rtol=2e-6,atol=1e-14)
        self.assertGreater(measured[1],measured[0])

if __name__=='__main__':unittest.main()
