"""Small-system basis sensitivity check; exact iid boundary sampling oracle."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import hadamard
from square_probe import Patch
from compare_thermal import reference
from thermal_estimators import epoq_records,summarize

def run():
    p=Patch(3,3,jb=2.);e,v=np.linalg.eigh(p.dense_h())
    rho=(v*np.exp(-(e-e.min())/1.8))@v.conj().T;rho=rho.real/np.trace(rho).real
    bs,truth=reference(p,rho,.2,.04)
    h=hadamard(p.d)/np.sqrt(p.d);rng=np.random.default_rng(20261029)
    rows=[];records={}
    for name,transform in [('electric',np.eye(p.d)),('magnetic',h)]:
        r=transform@rho@transform.T
        b=[np.array([transform@bb@transform.T for bb in setting]) for setting in bs]
        if r.min() < -1e-12:raise ValueError('Nonpositive basis weights')
        weights=np.maximum(r,0).ravel();weights/=weights.sum()
        ix=rng.choice(p.d**2,size=8192,p=weights);pairs=np.array(np.unravel_index(ix,(p.d,p.d))).T
        rec=epoq_records(b,pairs,2000,rng);records[name]=rec
        rows.append(dict(basis=name,normalization_probability=float(1/r.sum()),
            matching_endpoints=int(np.sum(pairs[:,0]==pairs[:,1])),
            summary=summarize(rec,2.8,1000,20261029)))
    path=Path(__file__).resolve().parent/'epoq_basis_check'
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,list):return [clean(v) for v in x]
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    path.with_suffix('.json').write_text(json.dumps(clean(dict(size=3,H0=.2,dt=.04,truth=truth,rows=rows,
        pairs=8192,shots_per_sign_preparation=2000,
        caveat='Dense iid oracle. Magnetic-basis Euclidean sampler not implemented. Basis rotation requires transformed observables and local Hadamards.')),indent=2)+'\n')
    np.savez_compressed(str(path)+'_records.npz',**records)
    print(json.dumps(clean(rows),indent=2))

if __name__=='__main__':run()
