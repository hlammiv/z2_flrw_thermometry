import argparse,tempfile,unittest
from pathlib import Path
import numpy as np
import function_null_pipeline as fp
from function_null import Lattice,SECTORS
from sector_adiabatic import compare_global

td=lambda a,b:.5*np.abs(np.linalg.eigvalsh(a-b)).sum()


class PipelineTests(unittest.TestCase):
    def test_split_jobs_reproduce_sector_null_on_3x3(self):
        with tempfile.TemporaryDirectory() as d:
            seeds=[11,12,13,14];ns=lambda **k:argparse.Namespace(outdir=d,size=3,je=.35,jb=2.,**k)
            for a in [1.,2.]:
                for s in seeds:fp.cmd_moments(ns(a=a,seed=s,probes=8,moments=1000,checkpoint=300,bounds='lanczos'))
                for sec in SECTORS:fp.cmd_lanczos(ns(a=a,sector=sec,levels=10,probe_seeds=seeds,probes=8,save_vectors=a==2.))
            fp.cmd_combine(argparse.Namespace(outdir=d,a_end=2.,temperature=1.8,grid=10000,order=None,tolerance=1e-10,
                                              probe_seeds=None,model_dir=None,moments_use=None))
            m=fp.Model(d);lat=Lattice(3)
            S=m.sqrt_apply(lat,np.eye(lat.d),{s:Path(d)/f'vectors_a2_{s}.npy' for s in m.low})
            rho=S@S.T;rho/=np.trace(rho)
            _,exact,_=compare_global(3,.35,2.,1.8,2.)
            self.assertLess(td(rho,exact),.005)
            # checkpoint/resume reproduces an uninterrupted moment file
            z=np.load(Path(d)/'moments_a1_s11.npz')['tr']
            d2=Path(d)/'resume';d2.mkdir();(d2/'bounds_a1.json').write_text((Path(d)/'bounds_a1.json').read_text())
            a=argparse.Namespace(outdir=str(d2),size=3,je=.35,jb=2.,a=1.,seed=11,probes=8,moments=1000,checkpoint=300,bounds='lanczos')
            real=fp.atomic_savez;calls=[]
            def interrupt(path,**data):
                real(path,**data);calls.append(path)
                if '.ckpt' in str(path) and len(calls)==2:raise KeyboardInterrupt   # stop after the 2nd checkpoint
            fp.atomic_savez=interrupt
            try:
                with self.assertRaises(KeyboardInterrupt):fp.cmd_moments(a)
            finally:fp.atomic_savez=real
            self.assertTrue((d2/'moments_a1_s11.ckpt.npz').exists());fp.cmd_moments(a)
            self.assertFalse((d2/'moments_a1_s11.ckpt.npz').exists())
            np.testing.assert_allclose(np.load(d2/'moments_a1_s11.npz')['tr'],z,rtol=0,atol=1e-10)


if __name__=='__main__':
    unittest.main()
