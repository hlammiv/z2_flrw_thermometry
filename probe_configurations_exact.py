"""Exact (dense, 3x3) rate scan at a_end: what does the stopped detector read, compared with energy and probe-site configurations?

Initial state: Gibbs state of H(1) at T0 (exact purification). Histories as history_tpq.py: H(a_end) shared, h0 = H a_end^q.
At a_end, for each history and rate, from the exact state:
  T_det    stopped detector (history_tpq.detector on the frozen H(a_end)), inverted on the exact Gibbs curve of H(a_end)
  T_E      energy of H(a_end)
  T_site   probe-site electric energy  -J_E sum_q <Z_c Z_q>  (the four bonds of the centre plaquette c)
  T_corner the electric link Z_0 Z_1 (observable index 1 of square_probe.Patch; what local_temperature.py calls T_loc)
  T_res    log(P_4 / P_0): P_k = probability that k of the four neighbours are aligned with c. Flipping c changes the electric
           energy by 2 J_E (2k - 4), so P_4 <-> P_0 is the transition at 8 J_E = 2.8, the detector gap.
All temperatures are inverted on the exact Gibbs curves of the same quantity at H(a_end), so quantum corrections cancel.

  python3 probe_configurations_exact.py --out ../results/probe_configurations_3x3.json
"""
import argparse,json
from pathlib import Path
import numpy as np
from square_probe import Patch
from thermal_estimators import evolve
from matrix_free import like
from history_tpq import HISTORY,time_at,detector


def psd_root(h,T):
    e,v=np.linalg.eigh(h);w=np.exp(-(e-e.min())/T/2);return (v*w)@v.conj().T


def detector_operators(frozen,args,probe):
    """Stopped-detector numerators as operators on the initial state (frozen H is time independent)."""
    I=np.eye(frozen.d,dtype=complex)
    wu=evolve(frozen,I,0.,args.tau,0.,1.5,args.dt,args.gap,args.coupling,probe,0)[:,1,:]
    wd=evolve(frozen,I,0.,args.tau,0.,1.5,args.dt,args.gap,args.coupling,probe,1)[:,0,:]
    return wu.conj().T@wu,wd.conj().T@wd


def measures(p,frozen,psi,args,probe,nb,hf):
    """Unnormalised records of the columns psi (purification): norm, energy, site, corner, P_k, detector up/down."""
    rho_d=np.sum(abs(psi)**2,axis=1);norm=rho_d.sum();zc=p.z[p.center]
    k=sum((zc*p.z[q]==1).astype(int) for q in nb);P=np.array([rho_d[k==j].sum() for j in range(5)])/norm
    site=-p.je*sum(np.sum(rho_d*zc*p.z[q]) for q in nb)/norm;corner=np.sum(rho_d*p.z[0]*p.z[1])/norm
    energy=np.sum(psi.conj()*(hf@psi)).real/norm
    au,ad=args.ops;up=np.sum(psi.conj()*(au@psi)).real;down=np.sum(psi.conj()*(ad@psi)).real
    return dict(energy=float(energy),site=float(site),corner=float(corner),P=P.tolist(),log_res=float(np.log(P[4]/P[0])),
                beta_op=float(np.log(down/up)/args.gap))


def invert(x,xs,Ts):
    xs=np.asarray(xs);Ts=np.asarray(Ts);s=np.argsort(xs)
    if not (np.all(np.diff(xs)>0) or np.all(np.diff(xs)<0)):return float('nan')
    return float(np.interp(x,xs[s],Ts[s],left=np.nan,right=np.nan))


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--temperatures',type=float,nargs='+',default=[1.8,1.4,1.1]);ap.add_argument('--a-end',type=float,default=4.)
    ap.add_argument('--hubble',type=float,nargs='+',default=[.2,.1,.05,.025,.0125])
    ap.add_argument('--tau',type=float,default=4.);ap.add_argument('--gap',type=float,default=2.8);ap.add_argument('--coupling',type=float,default=.08)
    ap.add_argument('--dt',type=float,default=.04);ap.add_argument('--out',required=True);a=ap.parse_args()
    p=Patch(3,3,je=.35,jb=2.);frozen=like(p,p.jb/a.a_end**2);hf=frozen.dense_h();h1=p.dense_h()
    probe=next(x for x in p.probes if x[0]=='plaquette');c=p.center
    a.ops=detector_operators(frozen,a,probe)
    nb=sorted({q for e in p.adj if len(e)==2 and c in e for q in e if q!=c});assert len(nb)==4
    grid=np.round(np.arange(.30,2.61,.05),3);G=[measures(p,frozen,psd_root(hf,T),a,probe,nb,hf) for T in grid]
    curve={k:[g[k] for g in G] for k in ['energy','site','corner','log_res','beta_op']}
    print('Gibbs curves monotone:',{k:bool(np.all(np.diff(v)>0) or np.all(np.diff(v)<0)) for k,v in curve.items()},flush=True)
    res=dict(config={k:v for k,v in vars(a).items() if k!='ops'},neighbours=nb,gibbs=dict(T=grid.tolist(),**curve),rows=[])
    def temps(m):return {f'T_{n}':invert(m[k],curve[k],grid) for n,k in [('det','beta_op'),('E','energy'),('site','site'),('corner','corner'),('res','log_res')]}
    for T0 in a.temperatures:
        F=psd_root(h1,T0)
        for h,q in HISTORY.items():
            for H in a.hubble:
                h0=H*a.a_end**q;end=evolve(p,F,0,time_at(a.a_end,h0,q),h0,q,a.dt)
                m=measures(p,frozen,end,a,probe,nb,hf);m.update(temps(m));m.update(T0=T0,history=h,H=H);res['rows'].append(m)
                print(f'T0={T0} {h:11s} H={H:<7g} T_det {m["T_det"]:.3f}  T_E {m["T_E"]:.3f}  T_site {m["T_site"]:.3f}  T_res {m["T_res"]:.3f}  '
                      f'T_corner {m["T_corner"]:.3f}  P_k {np.round(m["P"],4)}',flush=True)
        Path(a.out).write_text(json.dumps(res,indent=1))
    print('saved',a.out)


if __name__=='__main__':
    main()
