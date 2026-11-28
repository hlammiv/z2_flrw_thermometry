"""Corner-link temperature compared with the stopped detector and the total energy.

For each history set, three temperatures are read off the same static Gibbs reference of H(a_end) (hybrid curve at
T <= 1, TPQ grid above, as in detector_calibration.py --hybrid):
  T_det   from beta_op (the detector),
  T_E     from the total energy,
  T_loc   from the electric link Z_0 Z_1 between the corner plaquettes (0,0) and (1,0) (obs index 1, 'electric' of
          square_probe.Patch.observables), before the window. This is NOT at the probe site (the centre plaquette); it is
          the only link energy stored in the L = 5 records. Probe-site quantities: probe_configurations_exact.py (3x3).
The probe-site plaquette <X_c> (index 0) is not monotonic in T at a = 4 (it peaks near T = 0.9), so it defines no temperature.
No new simulation; bootstrap over history vectors only. The Gibbs-curve error is neglected: it is <= 0.004 in T on the
hybrid range T <= 1.6 (which contains every T_det here) and about 0.02 on the 8-vector TPQ grid above.

  python3 local_temperature.py --records RECORDS_DIR --out local_temperature.json
"""
import argparse,json
from pathlib import Path
import numpy as np
import detector_calibration as dc

PLAQ=slice(4,29)   # plaquette_i_j entries of history_tpq.observables at L = 5 (25 plaquettes)


def curves(D,rng):
    G=dc.load(sorted(str(x) for x in (D/'gibbs_aend4').glob('s_*')));n=len(G['T0.7/norm']);i=np.arange(n)
    Ts=sorted({float(k.split('/')[0][1:]) for k in G});rows=json.loads((D/'gibbs_hybrid_aend4/hybrid_gibbs.json').read_text())['rows']
    Th=max(r['T'] for r in rows);T=[];E=[];B=[];O=[]
    for r in sorted(rows,key=lambda r:r['T']):
        T.append(r['T']);E.append(r['energy'][0]);B.append(r['beta_op'][0]);O.append(np.array(r['obs']))
    for t in Ts:
        if t<=Th+1e-9:continue
        k=f'T{t:g}';w=G[f'{k}/norm'][i].sum();T.append(t);E.append(G[f'{k}/energy'][i].sum()/w)
        up,dn=G[f'{k}/stopped'][i].sum(0)/w;B.append(np.log(dn/up)/2.8);O.append(G[f'{k}/obs'][i].sum(0)/w)
    O=np.array(O);return np.array(T),np.array(E),np.array(B),O[:,1],O[:,0]


def inv(x,xs,Ts):
    return dc.invert(x,xs,Ts)


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--records',required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--bootstrap',type=int,default=2000);a=ap.parse_args()
    D=Path(a.records);rng=np.random.default_rng(7);T,E,B,X,P=curves(D,rng);res=dict(curve=dict(T=T.tolist(),probe_electric=X.tolist(),probe_plaquette=P.tolist()),sets={})
    print('Gibbs probe electric monotone:',bool(np.all(np.diff(X)<0) or np.all(np.diff(X)>0)))
    for T0 in ['1.8','1.4','1.1']:
        for sub,H in [('hist','0.1'),('hist_H0.05','0.05')]:
            dirs=sorted(str(x) for x in (D/f'aend4_T{T0}'/sub).glob('s_*'))
            if not dirs:continue
            R=dc.load(dirs);m=len(R['norm']);reps=[np.arange(m)]+[rng.integers(0,m,m) for _ in range(a.bootstrap)]
            for h in dc.HIST+(['null'] if False else []):
                def st(i):
                    w=R['norm'][i].sum();o=R[f'{h}/obs'][i].sum(0)/w;up,dn=R[f'{h}/stopped'][i].sum(0);e=R[f'{h}/energy'][i].sum()/w
                    s=np.argsort(E);return np.array([inv(np.log(dn/up)/2.8,B,T),float(np.interp(e,E[s],T[s],left=np.nan,right=np.nan)),inv(o[1],X,T),float(o[0])])
                v=np.array([st(i) for i in reps])
                with np.errstate(all='ignore'):se=np.nanstd(v[1:],0,ddof=1);dl=np.nanstd(v[1:,0]-v[1:,2],ddof=1)
                key=f'T0={T0} H={H} {h}';res['sets'][key]=dict(zip(['T_det','T_E','T_loc','probe_plaquette'],[[float(x),float(y)] for x,y in zip(v[0],se)]),T_det_minus_T_loc=[float(v[0,0]-v[0,2]),float(dl)],vectors=m)
                print(f'{key:32s} T_det {v[0,0]:.3f}({se[0]:.3f})  T_E {v[0,1]:.3f}({se[1]:.3f})  T_loc {v[0,2]:.3f}({se[2]:.3f})  T_det-T_loc {v[0,0]-v[0,2]:+.3f}({dl:.3f})')
    Path(a.out).write_text(json.dumps(res,indent=1));print('saved',a.out)


if __name__=='__main__':
    main()
