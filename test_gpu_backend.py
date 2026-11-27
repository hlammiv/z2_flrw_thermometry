"""GPU backend against the CPU path (run where CuPy and a CUDA device are available)."""
import argparse,unittest
import numpy as np
try:
    import cupy as cp
    import gpu_backend as gb
    HAVE=cp.cuda.runtime.getDeviceCount()>0
except Exception:
    HAVE=False
from matrix_free import FreePatch
from square_probe import Patch
from thermal_estimators import evolve,tpq
from history_tpq import observables,expectations


@unittest.skipUnless(HAVE,'no CuPy / CUDA device')
class GpuBackendTests(unittest.TestCase):
    def test_primitives(self):
        rng=np.random.default_rng(1)
        for L in [3,4]:
            f=FreePatch(L,L,je=.35,jb=2.,backend='numpy',low_bits=0);g=gb.GpuPatch(L,L,je=.35,jb=2.)
            np.testing.assert_array_equal(g.electric_cpu,f.electric)
            z=rng.normal(size=(f.d,3))+1j*rng.normal(size=(f.d,3))
            np.testing.assert_allclose(g.magnetic(cp.asarray(z),.17).get(),f.magnetic(z,.17),rtol=0,atol=1e-13)
            np.testing.assert_allclose(g.h_apply(cp.asarray(z),2.).get(),f.h_action(0,z,0),rtol=0,atol=1e-12)
            r=z.real.copy();np.testing.assert_allclose(g.h_apply(cp.asarray(r),2.).get(),f.h_action(0,r,0),rtol=0,atol=1e-12)
            for o in observables(f)+list(f.probes):
                np.testing.assert_allclose(g.pauli(cp.asarray(z),*o[1:]).get(),f.pauli(z,*o[1:]),rtol=0,atol=1e-15)
            np.testing.assert_allclose(g.expect(cp.asarray(z),observables(f)),expectations(f,z,observables(f)),rtol=1e-12,atol=1e-12)

    def test_evolution_detector_tpq(self):
        f=FreePatch(4,4,je=.35,jb=2.,backend='numba');g=gb.GpuPatch(4,4,je=.35,jb=2.)
        r=tpq(f,1/1.8,2,np.random.default_rng(3));rg=gb.tpq(g,1/1.8,2,np.random.default_rng(3))
        np.testing.assert_allclose(rg,r,rtol=0,atol=1e-12*abs(r).max())
        a=evolve(f,r,0,1.5,.2,1.5,.04);b=gb.evolve(g,r,0,1.5,.2,1.5,.04).get()
        np.testing.assert_allclose(b,a,rtol=0,atol=1e-11*abs(a).max())
        for init in [0,1]:
            a=evolve(f,r,.3,2.3,.2,1.5,.04,2.8,.08,f.probes[0],init);b=gb.evolve(g,r,.3,2.3,.2,1.5,.04,2.8,.08,g.probes[0],init).get()
            np.testing.assert_allclose(b,a,rtol=0,atol=1e-11*abs(a).max())

    def test_history_records(self):
        import history_tpq,history_gpu
        args=argparse.Namespace(a_end=1.3,hubble=.3,reference_hubble=.2,histories=['dark_energy','matter','radiation'],tau=1.,gap=2.8,
                                coupling=.08,probe='plaquette',dt=.05)
        p=Patch(3,3,je=.35,jb=2.);g=gb.GpuPatch(3,3,je=.35,jb=2.)
        field=tpq(p,1/1.8,3,np.random.default_rng(2))
        a=history_tpq.vectors(p,field,args);b=history_gpu.vectors(g,field,args)
        self.assertEqual(set(a),set(b))
        for k in a:np.testing.assert_allclose(b[k],a[k],rtol=1e-10,atol=1e-14,err_msg=k)

    def test_gibbs_reference_gpu_matches_cpu(self):
        import subprocess,sys,tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            common=['--size','3','--tpq','3','--batch','2','--seed','7','--temperatures','1','1.4','--tau','1','--dt','.05','--bootstrap','20']
            for script,sub in [('gibbs_reference_tpq.py','cpu'),('gibbs_reference_gpu.py','gpu')]:
                subprocess.run([sys.executable,script,*common,'--outdir',str(Path(d)/sub)],check=True,capture_output=True)
            for b in ['batch_0000.npz','batch_0001.npz']:
                za=np.load(Path(d)/'cpu'/b);zb=np.load(Path(d)/'gpu'/b)
                self.assertEqual(set(za.files),set(zb.files))
                for k in za.files:np.testing.assert_allclose(zb[k],za[k],rtol=1e-9,atol=1e-14,err_msg=k)

    def test_null_pipeline_gpu_matches_cpu(self):
        import tempfile,shutil
        from pathlib import Path
        import function_null_pipeline as fp
        from sector_adiabatic import SECTORS
        with tempfile.TemporaryDirectory() as d:
            ns=lambda **k:argparse.Namespace(outdir=d,size=3,je=.35,jb=2.,**k)
            for a in [1.,2.]:
                for s_ in [11,12]:fp.cmd_moments(ns(a=a,seed=s_,probes=4,moments=600,checkpoint=300,bounds='lanczos',gpu=False))
                for sec in SECTORS:fp.cmd_lanczos(ns(a=a,sector=sec,levels=6,probe_seeds=[11,12],probes=4,save_vectors=a==2.))
            dg=Path(d)/'gpu';dg.mkdir()
            for x in Path(d).glob('bounds_*.json'):shutil.copy(x,dg)
            fp.cmd_moments(argparse.Namespace(outdir=str(dg),size=3,je=.35,jb=2.,a=2.,seed=11,probes=4,moments=600,checkpoint=300,bounds='lanczos',gpu=True))
            a_=np.load(Path(d)/'moments_a2_s11.npz')['tr'];b_=np.load(dg/'moments_a2_s11.npz')['tr']
            np.testing.assert_allclose(b_,a_,rtol=0,atol=1e-9*abs(a_).max())
            fp.cmd_combine(argparse.Namespace(outdir=d,a_end=2.,temperature=1.8,grid=10000,order=None,tolerance=1e-10,probe_seeds=None,model_dir=None,moments_use=None))
            common=dict(outdir=d,vectors=4,batch=2,detector=True,tau=1.,gap=2.8,coupling=.08,probe='plaquette',dt=.05)
            fp.cmd_sample(argparse.Namespace(seed=5,model_dir=None,gpu=False,**common))
            md=Path(d)/'gm';md.mkdir()
            for x in ['model.npz','model.json']:shutil.copy(Path(d)/x,md)
            fp.cmd_sample(argparse.Namespace(seed=5,model_dir=str(md),gpu=True,**common))
            for b in ['batch_0000.npz','batch_0001.npz']:
                za=np.load(Path(d)/'samples_s5'/b);zb=np.load(md/'samples_s5'/b)
                for k in ['norm','obs','energy','stopped']:np.testing.assert_allclose(zb[k],za[k],rtol=1e-9,atol=1e-14,err_msg=k)


if __name__=='__main__':
    unittest.main()
