"""Exact 3x3 follow-ups to the referee report (A1, A2, A5): temperature along the history, crossover-matched
histories, and a detector gap/window/coupling scan.

All states are exact (dense purification of the Gibbs state of H(1) at T0, 512 levels), evolved with the same
product formula as the production runs (thermal_estimators.evolve, dt = 0.04). Read-out is the stopped detector of
probe_configurations_exact.py on the frozen H(a), inverted on the exact Gibbs curve of the same H(a) and the same
detector settings. The adiabatic null at a is the sector-resolved state of sector_adiabatic.compare_global.

  trajectory  A1: stop at a = 1 ... a_end and read T_det, T_E, the isentropic T_S (entropy of the initial Gibbs state)
              and T0/a, for each history, H(a_end) = 0.1 and the slow H(a_end) = 0.0125, and the null at each a.
  crossover   A2: histories matched at the rate H(a_c) at the bulk crossover a_c = 1.37 instead of at H(a_end).
  gapscan     A5: T_det - T_E at a_end = 4, H(a_end) = 0.1, over the detector gap, window length and coupling.

  python3 exact_3x3_followups.py trajectory --out ../results/exact_3x3_followups/trajectory.json
  python3 exact_3x3_followups.py crossover  --out ../results/exact_3x3_followups/crossover.json
  python3 exact_3x3_followups.py gapscan    --out ../results/exact_3x3_followups/gapscan.json
"""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from square_probe import Patch
from thermal_estimators import evolve
from matrix_free import like
from history_tpq import HISTORY,time_at
from sector_adiabatic import compare_global
import probe_configurations_exact as pce

GRID=np.round(np.arange(.30,2.61,.05),3)
A_C=1.37


def root(rho):
    e,v=np.linalg.eigh((rho+rho.conj().T)/2);return (v*np.sqrt(np.clip(e,0,None)))@v.conj().T


class Setup:
    def __init__(self,dt=.04):
        self.p=Patch(3,3,je=.35,jb=2.);self.dt=dt;p=self.p
        self.probe=next(x for x in p.probes if x[0]=='plaquette');c=p.center
        self.nb=sorted({q for e in p.adj if len(e)==2 and c in e for q in e if q!=c})
        self.h1=p.dense_h();self.cache={}

    def reader(self,a,gap=2.8,tau=4.,lam=.08):
        """Detector operators and exact Gibbs curves of the frozen H(a) for one detector setting."""
        key=(round(a,6),gap,tau,lam)
        if key in self.cache:return self.cache[key]
        frozen=like(self.p,self.p.jb/a**2);hf=frozen.dense_h()
        args=SimpleNamespace(gap=gap,tau=tau,coupling=lam,dt=self.dt);args.ops=pce.detector_operators(frozen,args,self.probe)
        G=[pce.measures(self.p,frozen,pce.psd_root(hf,T),args,self.probe,self.nb,hf) for T in GRID]
        curve={k:np.array([g[k] for g in G]) for k in ['energy','beta_op']}
        e=np.linalg.eigvalsh(hf);S=[]
        for T in GRID:
            w=np.exp(-(e-e.min())/T);z=w.sum();pr=w/z;S.append(float(-(pr*np.log(np.clip(pr,1e-300,None))).sum()))
        r=dict(frozen=frozen,hf=hf,args=args,curve=curve,entropy=np.array(S));self.cache[key]=r;return r

    def read(self,psi,r):
        m=pce.measures(self.p,r['frozen'],psi,r['args'],self.probe,self.nb,r['hf'])
        Td,Tlow=invert_branch(m['beta_op'],r['curve']['beta_op'],GRID)
        return dict(beta_op=m['beta_op'],energy=m['energy'],T_det=Td,T_det_branch_min=Tlow,
                    T_E=pce.invert(m['energy'],r['curve']['energy'],GRID))

    def entropy0(self,T0):
        e=np.linalg.eigvalsh(self.h1);w=np.exp(-(e-e.min())/T0);pr=w/w.sum();return float(-(pr*np.log(pr)).sum())


def null_state(T0,a):
    if abs(a-1)<1e-12:return None
    _,rho,_=compare_global(3,.35,2.,T0,a);return root(rho)


def invert_branch(x,xs,Ts):
    """Invert on the monotone branch of the curve that contains the highest grid temperature. At small a the
    detector curve turns over at low T (the gap is small against the paramagnetic gap); the turn lies below every
    temperature reached here, and points that fall below the branch return nan."""
    xs=np.asarray(xs);d=np.sign(np.diff(xs));k=len(d)-1
    while k>0 and d[k-1]==d[-1]:k-=1
    return pce.invert(x,xs[k:],np.asarray(Ts)[k:]),float(Ts[k])


def gap_of(x):return x['T_det']-x['T_E'] if np.isfinite(x['T_det']) and np.isfinite(x['T_E']) else float('nan')


def trajectory(a,s):
    rows=[];avals=a.a_values
    for T0 in a.temperatures:
        F=pce.psd_root(s.h1,T0);S0=s.entropy0(T0)
        for av in avals:
            r=s.reader(av);TS=pce.invert(S0,r['entropy'],GRID)
            nul=null_state(T0,av);x=s.read(F if nul is None else nul,r)
            rows.append(dict(T0=T0,a=av,history='null',T_S=TS,T0_over_a=T0/av,**x,gap=gap_of(x)))
        for h,q in HISTORY.items():
            for H in a.hubble:
                h0=H*a.a_end**q;psi=F.copy();tprev=0.
                for av in avals:
                    t=time_at(av,h0,q);psi=evolve(s.p,psi,tprev,t,h0,q,s.dt) if t>tprev else psi;tprev=t
                    r=s.reader(av);x=s.read(psi,r);TS=pce.invert(S0,r['entropy'],GRID)
                    rows.append(dict(T0=T0,a=av,history=h,H_end=H,H_at_a=H*(a.a_end/av)**q,T_S=TS,T0_over_a=T0/av,**x,gap=gap_of(x)))
                    print(f'T0={T0} {h:11s} H={H:<7g} a={av:<5g} T_det {x["T_det"]:.3f} T_E {x["T_E"]:.3f} T_S {TS:.3f} T0/a {T0/av:.3f}',flush=True)
    return rows


def crossover(a,s):
    rows=[];r=s.reader(a.a_end)
    for T0 in a.temperatures:
        F=pce.psd_root(s.h1,T0);xn=s.read(null_state(T0,a.a_end),r)
        rows.append(dict(T0=T0,history='null',**xn,gap=gap_of(xn)))
        for Hc in a.h_cross:
            for h,q in HISTORY.items():
                h0=Hc*A_C**q;psi=evolve(s.p,F,0.,time_at(a.a_end,h0,q),h0,q,s.dt);x=s.read(psi,r)
                rows.append(dict(T0=T0,history=h,H_cross=Hc,h0=h0,H_end=h0*a.a_end**(-q),**x,gap=gap_of(x),gap_minus_null=gap_of(x)-gap_of(xn)))
                print(f'T0={T0} H(a_c)={Hc:<5g} {h:11s} H(a_end)={h0*a.a_end**(-q):.4f} T_det-T_E {gap_of(x):+.4f} minus null {gap_of(x)-gap_of(xn):+.4f}',flush=True)
    return rows


def gapscan(a,s):
    settings=[(g,4.,.08) for g in a.gaps]+[(2.8,t,.08) for t in a.taus if t!=4.]+[(2.8,4.,l) for l in a.lams if l!=.08]
    settings+=[(g,8.,.08) for g in a.gaps if g!=2.8 and 8. in a.taus]
    ends={}
    for T0 in a.temperatures:
        F=pce.psd_root(s.h1,T0);ends[(T0,'null')]=null_state(T0,a.a_end)
        for h,q in HISTORY.items():
            h0=.1*a.a_end**q;ends[(T0,h)]=evolve(s.p,F,0.,time_at(a.a_end,h0,q),h0,q,s.dt)
    rows=[]
    for g,t,l in settings:
        r=s.reader(a.a_end,g,t,l);mono=bool(np.all(np.diff(r['curve']['beta_op'])>0) or np.all(np.diff(r['curve']['beta_op'])<0))
        for (T0,h),psi in ends.items():
            x=s.read(psi,r);rows.append(dict(gap_energy=g,tau=t,coupling=l,curve_monotone=mono,T0=T0,history=h,**x,gap=gap_of(x)))
        print(f'Delta={g} tau={t} lam={l} monotone={mono}: '+' '.join(f'{h[:3]}@{T0}:{x["gap"]:+.3f}' for x in rows[-len(ends):] for h,T0 in [(x["history"],x["T0"])]),flush=True)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('mode',choices=['trajectory','crossover','gapscan']);ap.add_argument('--out',required=True)
    ap.add_argument('--temperatures',type=float,nargs='+',default=[1.8,1.4,1.1]);ap.add_argument('--a-end',type=float,default=4.)
    ap.add_argument('--a-values',type=float,nargs='+',default=[1.,1.25,1.37,1.5,1.75,2.,2.5,3.,3.5,4.])
    ap.add_argument('--hubble',type=float,nargs='+',default=[.1,.0125])
    ap.add_argument('--h-cross',type=float,nargs='+',default=[.1,.5,.85])
    ap.add_argument('--gaps',type=float,nargs='+',default=[1.4,2.1,2.8,3.5,4.2,5.6])
    ap.add_argument('--taus',type=float,nargs='+',default=[4.,8.]);ap.add_argument('--lams',type=float,nargs='+',default=[.08,.04])
    ap.add_argument('--dt',type=float,default=.04);a=ap.parse_args()
    t0=time.time();s=Setup(a.dt);rows=dict(trajectory=trajectory,crossover=crossover,gapscan=gapscan)[a.mode](a,s)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(mode=a.mode,config=vars(a),a_cross=A_C,grid=GRID.tolist(),rows=rows,seconds=time.time()-t0),indent=1))
    print('saved',out,f'{time.time()-t0:.0f}s')


if __name__=='__main__':
    main()
