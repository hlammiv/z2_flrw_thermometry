"""detector_calibration.py recovers known temperatures from synthetic Gibbs and history records."""
import json,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np

GAP=2.8
CFG=dict(je=.35,jb=2.,a_end=2.,tau=4.,gap=GAP,coupling=.08,probe='plaquette',dt=.04)


def beta_op(T):return .8/T+.05/T**2          # any monotone curve
def energy(T):return -30./T


def stopped(T,w):
    up=w*1e-3;return np.array([[up,up*np.exp(GAP*beta_op(T))]])


class CalibrationTests(unittest.TestCase):
    def test_recovers_temperature_and_flags_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);g=d/'gibbs/s_1';g.mkdir(parents=True);rec={}
            for T in [.8,1.,1.2,1.4,1.6]:
                w=np.array([2.]);rec[f'T{T:g}/norm']=w;rec[f'T{T:g}/energy']=w*energy(T);rec[f'T{T:g}/stopped']=stopped(T,2.)
            np.savez(g/'batch_0000.npz',**rec);(g/'config.json').write_text(json.dumps(dict(config=CFG)))
            truth={'dark_energy':1.05,'matter':1.15,'radiation':1.3}
            h=d/'hist/s_1';h.mkdir(parents=True);w=3.;rec=dict(norm=np.array([w]))
            for k,T in truth.items():rec[f'{k}/energy']=np.array([w*energy(T)]);rec[f'{k}/stopped']=stopped(T,w)
            np.savez(h/'batch_0000.npz',**rec);(h/'config.json').write_text(json.dumps(dict(config=dict(CFG,gap=GAP))))
            out=d/'cal.json'
            r=subprocess.run([sys.executable,'detector_calibration.py','--gibbs',str(g),'--hist',str(h),'--out',str(out),'--bootstrap','20'],capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            res=json.loads(out.read_text())['hist']['results']
            for k,T in truth.items():
                # linear interpolation on a 0.2 grid of a smooth curve: a few 1e-3 in T
                self.assertAlmostEqual(res[k]['T_det'][0],T,delta=.01)
                self.assertAlmostEqual(res[k]['T_E'][0],T,delta=.01)
            (h/'config.json').write_text(json.dumps(dict(config=dict(CFG,a_end=4.))))
            r=subprocess.run([sys.executable,'detector_calibration.py','--gibbs',str(g),'--hist',str(h),'--out',str(out),'--bootstrap','5'],capture_output=True,text=True)
            self.assertEqual(r.returncode,1);self.assertIn('a_end',r.stdout)


if __name__=='__main__':
    unittest.main()
