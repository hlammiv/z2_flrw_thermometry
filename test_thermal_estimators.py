import unittest
import numpy as np
from scipy.linalg import expm,hadamard
from square_probe import Patch
from thermal_estimators import (tpq,evolve,effects,joint_probabilities,epoq_records,
    tpq_records,transfer_density,EuclideanSampler,summarize,
    MagneticEuclideanSampler,magnetic_transfer_density)


class ThermalEstimatorChecks(unittest.TestCase):
    def setUp(self):
        self.p=Patch(2,2,jb=2.);self.beta=1/1.8

    def test_tpq_exponential_action(self):
        rng=np.random.default_rng(17)
        r=(rng.normal(size=(16,8))+1j*rng.normal(size=(16,8)))/np.sqrt(32)
        expected=expm(-self.beta*self.p.dense_h()/2)@r
        actual=tpq(self.p,self.beta,8,np.random.default_rng(17))
        np.testing.assert_allclose(actual,expected,atol=1e-12)

    def test_joint_effects_and_full_epoq_reconstruction(self):
        p=self.p;out=evolve(p,np.eye(p.d,dtype=complex),0,1,.2,1.5,.02,2.8,.08,p.probes[0],0)
        b=effects(p,out,p.observables[2])
        np.testing.assert_allclose(b.sum(axis=0),np.eye(p.d),atol=1e-12)
        rho=expm(-self.beta*p.dense_h()).real;rho/=np.trace(rho)
        pairs=np.array(np.unravel_index(np.arange(p.d**2),(p.d,p.d))).T
        rec=epoq_records([b,b],pairs,None,np.random.default_rng(1))
        weighted=rho.ravel()@rec
        expected=np.einsum('ij,kji->k',rho,b).real
        np.testing.assert_allclose(weighted[1:5]/weighted[0],expected,atol=1e-12)
        # Independently reconstruct the same POVM from propagated random vectors.
        vec=tpq(p,self.beta,5,np.random.default_rng(3))
        direct=evolve(p,vec,0,1,.2,1.5,.02,2.8,.08,p.probes[0],0)
        from_effects=tpq_records([b],vec,None,np.random.default_rng(2))[:,1:]
        np.testing.assert_allclose(from_effects,joint_probabilities(p,direct,p.observables[2]),atol=1e-11)

    def test_euclidean_transfer_second_order(self):
        exact=expm(-self.beta*self.p.dense_h()).real;exact/=np.trace(exact)
        errors=[]
        for m in [8,16,32]:
            r=transfer_density(self.p,self.beta,m);r/=np.trace(r)
            self.assertGreater(r.min(),0)
            errors.append(np.linalg.norm(r-exact))
        self.assertGreater(errors[0]/errors[1],3.8)
        self.assertGreater(errors[1]/errors[2],3.8)

    def test_heatbath_conditional_matches_transfer_path(self):
        sampler=EuclideanSampler(self.p,self.beta,8,2,np.random.default_rng(12))
        eps=self.beta/8
        def logweight(s):
            values=((1-s)//2)@(1<<np.arange(self.p.n))
            w=np.ones(9);w[[0,-1]]=.5
            return -eps*np.sum(w*self.p.electric[values])+sampler.k*np.sum(s[:-1]*s[1:])
        s=sampler.spins[0].copy()
        for t in [0,4,8]:
            for bit in range(self.p.n):
                field=sampler.weights[t]*(sampler.boundary[bit]+sum(s[t,j] for j in sampler.neighbors[bit]))
                if t>0:field+=sampler.k*s[t-1,bit]
                if t<8:field+=sampler.k*s[t+1,bit]
                plus=s.copy();minus=s.copy();plus[t,bit]=1;minus[t,bit]=-1
                self.assertAlmostEqual(logweight(plus)-logweight(minus),2*field,places=11)

    def test_unresolved_normalization_not_hidden(self):
        result=summarize(np.zeros((8,9)),2.8,100)
        self.assertEqual(result['invalid_bootstrap_fraction'],1.)
        self.assertTrue(np.isnan(result['estimate']).all())

    def test_detector_ratio_cancels_normalization(self):
        records=np.zeros((8,9));records[:,3]=.01;records[:,5]=.02
        result=summarize(records,2.8,100)
        self.assertTrue(np.isnan(result['estimate'][:3]).all())
        self.assertAlmostEqual(result['estimate'][3],np.log(2)/2.8)
        self.assertTrue(np.isfinite(np.array(result['ci95'])[:,3]).all())

    def test_magnetic_transfer_and_path_constraints(self):
        p=self.p;h=hadamard(p.d)/np.sqrt(p.d)
        exact=h@expm(-self.beta*p.dense_h())@h
        errors=[np.linalg.norm(magnetic_transfer_density(p,self.beta,m)-exact) for m in [8,16,32]]
        self.assertGreater(errors[0]/errors[1],3.8)
        self.assertGreater(errors[1]/errors[2],3.8)
        sampler=MagneticEuclideanSampler(p,self.beta,8,4,np.random.default_rng(8))
        for _ in range(10):sampler.sweep()
        for t in range(8):
            next_state=sampler.spins[:,t,:].copy()
            for link,adj in enumerate(p.adj):
                for bit in adj:next_state[:,bit]*=np.where(sampler.flips[:,t,link],-1,1)
            np.testing.assert_array_equal(next_state,sampler.spins[:,t+1,:])


if __name__=='__main__':unittest.main()
