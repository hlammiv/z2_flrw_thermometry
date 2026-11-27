"""Exact (dense) reference for large_thermal.py at L <= 3: the same evaluate() applied to the Gibbs state.

The Gibbs state of H(a=1) at T0 is pushed through the same history, detector window and readout as the TPQ and
EPoQ samples (columns sqrt(w_n)|n> of the eigenbasis; the trace is the column sum). The output has the summary
layout of large_thermal.py (P_up, P_down, Wilson_2x2, beta_operational), with no sampling error. The EPoQ target is
the M-slice magnetic-basis transfer density (the target of MagneticEuclideanSampler), not the continuum Gibbs state; their difference is the Euclidean slice bias, which
the script also reports.

  python3 exact_large_thermal.py --size 3 --temperature 1.1 --out X.json
"""
import argparse,json
import numpy as np
import large_thermal as lt
from square_probe import Patch
from thermal_estimators import summarize


def exact_summary(p,field,dt,c,gap):
    _,exact,spatial=lt.evaluate(p,field,dt,1,np.random.default_rng(0),c)
    tot=exact.sum(0);rec=np.tile(tot/tot[0],(2,1))
    s=summarize(rec,gap,bootstrap=2);return dict(names=s['names'],estimate=s['estimate'],spatial=(spatial.sum(0)/tot[0]).tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--size',type=int,default=3);ap.add_argument('--temperature',type=float,default=1.1)
    ap.add_argument('--slices',type=int,default=16);ap.add_argument('--dt',type=float,default=.04);ap.add_argument('--out',required=True)
    a=ap.parse_args();c=lt.full_config(dict(size=a.size,temperature=a.temperature,basis='magnetic',slices=a.slices))
    p=Patch(a.size,a.size,je=c['je'],jb=c['jb']);H=p.dense_h();e,v=np.linalg.eigh(H);beta=1/a.temperature
    gibbs=exact_summary(p,v*np.exp(-beta*(e-e.min())/2),a.dt,c,c['gap'])
    from thermal_estimators import magnetic_transfer_density
    W=np.eye(p.d)                                   # Hadamard on every bit, in the simulator basis (as lt.epoq_states)
    for bit,perm in enumerate(p.perms):W=(p.z[bit,:,None]*W+W[perm])/np.sqrt(2)
    R=W@magnetic_transfer_density(p,beta,a.slices)@W.T;R=(R+R.T)/2;w,u=np.linalg.eigh(R);w=np.clip(w,0,None)
    sliced=exact_summary(p,u*np.sqrt(w/w.max()),a.dt,c,c['gap'])
    out=dict(config=c,gibbs=gibbs,slices_target=sliced)
    print('names',gibbs['names']);print('Gibbs   ',np.round(gibbs['estimate'],6));print(f'M={a.slices} ',np.round(sliced['estimate'],6))
    json.dump(out,open(a.out,'w'),indent=1);print('saved',a.out)


if __name__=='__main__':
    main()
