"""GPU (CuPy) version of large_thermal.evaluate: same history, window, readout and output layout.

The state preparation (TPQ filter, EPoQ superpositions) stays on the CPU with square_probe.Patch. Columns are moved to
the device and evolved with gpu_backend.evolve, which applies the same fused Strang product as the CPU path; the joint
probabilities and unprobed spatial expectations are formed on the device. Shot sampling uses the same CPU generator
in the same order as the CPU path, so for the same inputs the shot records agree to rounding.

Only plaquette probes (no Z part) are supported, as in gpu_backend.
  large_thermal.py ... --backend gpu
"""
import numpy as np
import cupy as cp
import gpu_backend as gb
from thermal_estimators import sample_joint
import large_thermal as lt


class GpuEvaluate:
    def __init__(self,p):
        self.p=p;self.g=gb.GpuPatch(p.nx,p.ny,je=p.je,jb=p.jb)
        if self.g.d!=p.d or not np.allclose(self.g.electric_cpu,p.electric):raise SystemExit('GpuPatch and Patch bases differ')
        self.spatial=lt.spatial_observables(p)

    def __call__(self,p,field,dt,shots,rng,c=None):
        c=lt.full_config(c or {});g=self.g
        h0,q,t0,t1=c['h0'],lt.HISTORY[c['history']],c['detector_start'],c['detector_stop']
        probe=next(x for x in p.probes if x[0]==c['probe'])
        norm=np.sum(abs(field)**2,axis=0);obs=p.observables[2]
        pre=gb.evolve(g,field,0,t0,h0,q,dt)
        cols=[norm];exact=[norm]
        for s in [0,1]:
            out=gb.evolve(g,pre,t0,t1,h0,q,dt,c['gap'],c['coupling'],probe,s);pr=[]
            for k in [0,1]:
                x=cp.ascontiguousarray(out[:,k,:]);n=cp.sum(abs(x)**2,axis=0);m=cp.sum(x.conj()*g.pauli(x,*obs[1:]),axis=0).real
                pr.extend([((n-m)/2).get(),((n+m)/2).get()])
            del out;probs=np.array(pr).T
            exact.extend(probs.T)
            cols.extend((norm[:,None]*sample_joint(probs/norm[:,None],shots,rng)).T)
        zero=gb.evolve(g,pre,t0,t1,h0,q,dt)
        spatial=g.expect(zero,self.spatial);del zero,pre;cp.get_default_memory_pool().free_all_blocks()
        return np.array(cols).T,np.array(exact).T,spatial
