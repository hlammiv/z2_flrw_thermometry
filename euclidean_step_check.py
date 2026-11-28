"""Exact size of the EPoQ finite-Euclidean-step bias on the detector ratio (dense, <= 3x3).

The magnetic-basis sampler targets R_M = magnetic_transfer_density(p, beta, M), not exp(-beta H). This script rotates
R_M into the simulator basis with the same local Hadamards as large_thermal.epoq_states, checks that it converges to
the exact Gibbs state as M grows, and evaluates beta_op, P_up, P_down and W2x2 under the same history, window and
detector as large_thermal (default config), for exact Gibbs and for M slices. No sampling.

  python3 euclidean_step_check.py --size 3 --temperatures 1.1 1.4 1.8 --slices 8 16 32 64 --out ../analysis/euclidean_step_3x3.json
"""
import argparse,json
from pathlib import Path
import numpy as np
from square_probe import Patch
from thermal_estimators import evolve,effects,magnetic_transfer_density
import large_thermal as lt


def rotation(p):
    w=np.eye(p.d)
    for bit,perm in enumerate(p.perms):w=(p.z[bit,:,None]*w+w[perm])/np.sqrt(2)
    return w


def observables(p,rho,bs,gap):
    v=np.array([np.einsum('ij,ji->',rho,b).real for b in bs])/np.trace(rho).real   # 8 effects, order as epoq_records
    up=v[2:4].sum();dn=v[4:6].sum();w=.5*np.sum(v*np.tile([-1,1,-1,1],2))
    return dict(P_up=float(up),P_down=float(dn),Wilson_2x2=float(w),beta_operational=float(np.log(dn/up)/gap))


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--size',type=int,default=3)
    ap.add_argument('--temperatures',type=float,nargs='+',default=[1.1,1.4,1.8]);ap.add_argument('--slices',type=int,nargs='+',default=[8,16,32,64])
    ap.add_argument('--dt',type=float,default=.04);ap.add_argument('--out',required=True);a=ap.parse_args()
    if a.size>3:raise SystemExit('dense check limited to <= 3x3')
    c=lt.full_config(dict(size=a.size,basis='magnetic'));p=Patch(a.size,a.size,je=c['je'],jb=c['jb'])
    h0,q,t0,t1=c['h0'],lt.HISTORY[c['history']],c['detector_start'],c['detector_stop'];probe=next(x for x in p.probes if x[0]==c['probe'])
    pre=evolve(p,np.eye(p.d,dtype=complex),0,t0,h0,q,a.dt)
    bs=[]
    for s in [0,1]:bs.extend(effects(p,evolve(p,pre,t0,t1,h0,q,a.dt,c['gap'],c['coupling'],probe,s),p.observables[2]))
    W=rotation(p);H=p.dense_h();e,v=np.linalg.eigh(H);out=dict(config=c,size=a.size,dt=a.dt,rows=[])
    for T in a.temperatures:
        beta=1/T;rho=(v*np.exp(-beta*(e-e.min())))@v.conj().T;ex=observables(p,rho,bs,c['gap'])
        row=dict(T=T,exact=ex,slices={})
        print(f'T={T}: exact beta_op {ex["beta_operational"]:.5f} W2x2 {ex["Wilson_2x2"]:.4f}')
        for M in a.slices:
            R=W@magnetic_transfer_density(p,beta,M)@W.T;dist=float(np.linalg.norm(R/np.trace(R)-rho/np.trace(rho).real))
            o=observables(p,R,bs,c['gap']);row['slices'][M]=dict(o,frobenius_to_gibbs=dist)
            print(f'   M={M:3d}  eps={beta/M:.4f}  |rho_M-rho| {dist:.2e}  beta_op {o["beta_operational"]:.5f} '
                  f'(shift {o["beta_operational"]-ex["beta_operational"]:+.5f}, rel {o["beta_operational"]/ex["beta_operational"]-1:+.3f})  W2x2 shift {o["Wilson_2x2"]-ex["Wilson_2x2"]:+.5f}')
        out['rows'].append(row)
    Path(a.out).write_text(json.dumps(out,indent=1));print('saved',a.out)


if __name__=='__main__':
    main()
