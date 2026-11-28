"""Paired 5x5 rate scan at a_end = 4: T_det and T_E against H(a_end) for the matter and radiation histories.

The runs at every rate use the same TPQ seeds, so differences between rates are paired. T_det inverts the stopped-detector
beta_op on the central Gibbs curve of H(4) (hybrid + TPQ, local_temperature.curves); T_E inverts the energy on the same curve.
Errors: bootstrap over vectors only (the Gibbs curve is held fixed, so it cancels in paired differences but is not in the
pointwise errors). Only seeds present at every rate of a history are used.

  python3 rate_scan_5x5.py --out ../results/lenore_20261117/campaign_5x5_overnight/analysis/rate_scan_5x5_aend4_T1.8.json
"""
import argparse,json
from pathlib import Path
import numpy as np
import detector_calibration as dc,local_temperature as lt

D=Path(__file__).resolve().parent.parent/'results/lenore_20261117/campaign_5x5_overnight/records/campaign_5x5_coldlong_20261122'
RUNS={'matter':{.1:'hist',.05:'hist_H0.05',.025:'hist_H0.025',.0125:'hist_H0.0125_matter'},
      'radiation':{.1:'hist',.05:'hist_H0.05',.025:'hist_H0.025',.0125:'hist_H0.0125'}}


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--temperature',type=float,default=1.8)
    ap.add_argument('--reps',type=int,default=4000);ap.add_argument('--seed',type=int,default=3);ap.add_argument('--gap',type=float,default=2.8)
    ap.add_argument('--out',required=True);a=ap.parse_args()
    base=D/f'aend4_T{a.temperature}';T,E,B,_,_=lt.curves(D,None);s=np.argsort(E);out=dict(temperature=a.temperature,a_end=4,histories={})
    for h,runs in RUNS.items():
        runs={H:sub for H,sub in runs.items() if any((base/sub).glob('s_*/batch_0000.npz'))}
        seeds=sorted(set.intersection(*[{x.parent.name for x in (base/sub).glob('s_*/batch_0000.npz')} for sub in runs.values()]))
        Hs=sorted(runs,reverse=True);R={H:dc.load([str(base/runs[H]/x) for x in seeds]) for H in Hs};n=len(seeds)
        rng=np.random.default_rng(a.seed);reps=[np.arange(n)]+[rng.integers(0,n,n) for _ in range(a.reps)]
        def st(i,H):
            r=R[H];up,dn=r[f'{h}/stopped'][i].sum(0);e=r[f'{h}/energy'][i].sum()/r['norm'][i].sum()
            return dc.invert(np.log(dn/up)/a.gap,B,T),float(np.interp(e,E[s],T[s]))
        v=np.array([[st(i,H) for H in Hs] for i in reps]);c=v[0];b=v[1:];d=v[...,0]-v[...,1]
        sd=lambda x:float(np.nanstd(x,ddof=1))
        rows=[dict(H=H,T_det=[float(c[k,0]),sd(b[:,k,0])],T_E=[float(c[k,1]),sd(b[:,k,1])],diff=[float(d[0,k]),sd(d[1:,k])]) for k,H in enumerate(Hs)]
        steps=[dict(H_from=Hs[k],H_to=Hs[k+1],dT_det=[float(c[k+1,0]-c[k,0]),sd(b[:,k+1,0]-b[:,k,0])],
                    d_diff=[float(d[0,k+1]-d[0,k]),sd(d[1:,k+1]-d[1:,k])]) for k in range(len(Hs)-1)]
        out['histories'][h]=dict(seeds=seeds,runs={str(H):runs[H] for H in Hs},rows=rows,paired_steps=steps,
                                 invalid_fraction=float(np.isnan(v).mean()))
        print(h,len(seeds),'vectors')
        for r in rows:print(f"  H={r['H']:<7g} T_det {r['T_det'][0]:.3f}({r['T_det'][1]:.3f})  T_E {r['T_E'][0]:.3f}({r['T_E'][1]:.3f})  diff {r['diff'][0]:+.3f}({r['diff'][1]:.3f})")
        for q in steps:print(f"  {q['H_from']}->{q['H_to']}: dT_det {q['dT_det'][0]:+.3f}({q['dT_det'][1]:.3f})  d(diff) {q['d_diff'][0]:+.3f}({q['d_diff'][1]:.3f})")
    Path(a.out).write_text(json.dumps(out,indent=1));print('saved',a.out)


if __name__=='__main__':
    main()
