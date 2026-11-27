"""EPoQ matching probability p_match(T) from the magnetic-basis Euclidean sampler alone (no real-time evolution).

p_match is the fraction of sampled open paths whose endpoints coincide; EPoQ resolves its normalisation only
through these. Chains are independent (vectorised); after burn-in each chain contributes one pair every `thin`
sweeps, and the error is the standard error over chain means (chains are independent). At L = 3 the
continuum-time and M-slice exact values are printed for comparison.

  python3 epoq_pmatch.py --size 4 --temperatures 1.8 1.4 1.1 --chains 64 --burn 4000 --thin 100 --draws 16 --out X.json
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from square_probe import Patch
from thermal_estimators import MagneticEuclideanSampler,magnetic_transfer_density


def exact_3x3(T,slices):
    p=Patch(3,3,je=.35,jb=2.);R=magnetic_transfer_density(p,1/T,slices);return float(np.trace(R)/R.sum())


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--size',type=int,default=4);ap.add_argument('--temperatures',type=float,nargs='+',default=[1.8,1.4,1.1])
    ap.add_argument('--slices',type=int,default=16);ap.add_argument('--chains',type=int,default=64)
    ap.add_argument('--burn',type=int,default=4000);ap.add_argument('--thin',type=int,default=100);ap.add_argument('--draws',type=int,default=16)
    ap.add_argument('--seed',type=int,default=20261124);ap.add_argument('--out',required=True);a=ap.parse_args()
    p=Patch(a.size,a.size,je=.35,jb=2.);res=dict(config=vars(a),results={})
    for T in a.temperatures:
        t0=time.perf_counter();rng=np.random.default_rng([a.seed,int(round(T*1000))])
        s=MagneticEuclideanSampler(p,1/T,a.slices,a.chains,rng)
        for _ in range(a.burn):s.sweep()
        m=np.zeros((a.chains,a.draws))
        for k in range(a.draws):
            for _ in range(a.thin):s.sweep()
            pr=s.pairs();m[:,k]=pr[:,0]==pr[:,1]
        cm=m.mean(1);pm=float(m.mean());se=float(cm.std(ddof=1)/np.sqrt(a.chains))
        r=dict(p_match=pm,standard_error=se,matches=int(m.sum()),pairs=int(m.size),seconds=time.perf_counter()-t0,
               ln_inv_per_plaquette=float(-np.log(pm)/a.size**2) if pm>0 else None)
        if a.size==3:r.update(exact_M_slices=exact_3x3(T,a.slices))
        res['results'][f'{T:g}']=r;print(f'T {T:g}: p_match {pm:.4f}({se:.4f})  {int(m.sum())}/{m.size}  {r["seconds"]:.0f} s'
                                          +(f'  exact(M={a.slices}) {r["exact_M_slices"]:.4f}' if a.size==3 else ''),flush=True)
        Path(a.out).write_text(json.dumps(res,indent=1))
    print('saved',a.out)


if __name__=='__main__':
    main()
