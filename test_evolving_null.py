import unittest
import numpy as np
from evolving_null import parser,scan,time_at,HISTORY,Model,response_operators,readout,exact_readout
from cosmology_scan import scale


class EvolvingNullTests(unittest.TestCase):
    def test_static_gibbs_state_equals_every_null(self):
        out=scan(parser().parse_args(['--size','2','--histories','matter','--h0','.2','--centres','1.5',
            '--durations','2','--probes','plaquette','--gaps','2.8','--outdir','unused']))
        static=[c for c in out['cells'] if c['history']=='static'];self.assertEqual(len(static),1)
        c=static[0]
        for key in ['energy_start','energy_centre','isentropic_start','isentropic_centre']:
            self.assertAlmostEqual(c['temperatures'][key],1.8,places=8)
        for null in ['drift_energy','drift_isentropic','frozen','adiabatic']:
            for name,value in c['actual'].items():self.assertAlmostEqual(c[null][name],value,places=10)
        moving=[c for c in out['cells'] if c['history']=='matter'][0]
        self.assertAlmostEqual(moving['a_start'],scale(moving['t_start'],.2,1.5))
        # Expansion makes the nulls distinct hypotheses.
        self.assertGreater(abs(moving['frozen']['P_down_per_coupling2']/moving['drift_energy']['P_down_per_coupling2']-1),1e-4)
        self.assertTrue(0<moving['actual']['P_up_per_coupling2']<moving['actual']['P_down_per_coupling2'])

    def test_leading_order_matches_joint_evolution(self):
        m=Model(2,.35,2.);p=m.p;rho=m.gibbs(1.,1.8);t0,t1,h0,q,dt=.5,2.5,.2,1.5,.04
        for probe in p.probes:
            for gap in [1.,2.8]:
                k=response_operators(p,t0,t1,h0,q,dt,[gap],[probe])[0][(probe[0],gap)];lead=readout(rho,k,gap)
                errors=[]
                for lam in [.04,.02]:
                    exact=exact_readout(p,rho,t0,t1,h0,q,dt,gap,lam,probe)
                    errors.append([exact['P_up']/lam**2/lead['P_up_per_coupling2']-1,
                                   exact['P_down']/lam**2/lead['P_down_per_coupling2']-1])
                    self.assertAlmostEqual(exact['beta_operational'],lead['beta_operational'],delta=30*lam**2)
                errors=abs(np.array(errors));self.assertLess(errors[1].max(),2e-3)
                # Remaining difference is the order-coupling^4 correction: quartered on halving.
                np.testing.assert_allclose(errors[0]/errors[1],4,rtol=.1)

    def test_slow_expansion_approaches_adiabatic_null_not_gibbs(self):
        out=scan(parser().parse_args(['--size','2','--histories','matter','--h0','.02','--centres','2.',
            '--durations','4','--probes','plaquette','--gaps','2.8','--outdir','unused']))
        c=[c for c in out['cells'] if c['history']=='matter'][0];key='P_up_per_coupling2'
        near=abs(c['actual'][key]/c['adiabatic'][key]-1);far=abs(c['actual'][key]/c['drift_energy'][key]-1)
        self.assertLess(near,5e-3);self.assertGreater(far,10*near)

    def test_time_at_inverts_scale(self):
        for q in HISTORY.values():
            self.assertAlmostEqual(scale(time_at(2.3,.2,q),.2,q),2.3)


if __name__=='__main__':unittest.main()
