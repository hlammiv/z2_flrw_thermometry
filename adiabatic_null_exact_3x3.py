"""Exact 3x3 adiabatic null at a_end, read out exactly like probe_configurations_exact.py.

The ideal slow limit of the closed evolution carries the Gibbs weight of each level of H(1) to the level of the same rank
within its own D4 sector of H(a_end) (sector_adiabatic.py). Here that state is built exactly (sector-resolved and, for
comparison, global rank), purified as rho^(1/2), and passed through the same measures/inversion as the exact rate scan,
so its T_det - T_E is directly comparable with the slow-history rows of results/probe_configurations_3x3*.json.

  python3 adiabatic_null_exact_3x3.py --out ../results/adiabatic_null_exact_3x3.json
"""
import argparse,json
from pathlib import Path
import numpy as np
import probe_configurations_exact as pce
from sector_adiabatic import compare_global
from square_probe import Patch
from matrix_free import like


def root(rho):
    e,v=np.linalg.eigh((rho+rho.conj().T)/2);return (v*np.sqrt(np.clip(e,0,None)))@v.conj().T


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--temperatures',type=float,nargs='+',default=[1.8,1.4,1.1]);ap.add_argument('--a-end',type=float,default=4.)
    ap.add_argument('--tau',type=float,default=4.);ap.add_argument('--gap',type=float,default=2.8);ap.add_argument('--coupling',type=float,default=.08)
    ap.add_argument('--dt',type=float,default=.04);ap.add_argument('--out',required=True);a=ap.parse_args()
    p=Patch(3,3,je=.35,jb=2.);frozen=like(p,p.jb/a.a_end**2);hf=frozen.dense_h()
    probe=next(x for x in p.probes if x[0]=='plaquette');c=p.center;a.ops=pce.detector_operators(frozen,a,probe)
    nb=sorted({q for e in p.adj if len(e)==2 and c in e for q in e if q!=c})
    grid=np.round(np.arange(.30,2.61,.05),3);G=[pce.measures(p,frozen,pce.psd_root(hf,T),a,probe,nb,hf) for T in grid]
    curve={k:[g[k] for g in G] for k in ['energy','site','corner','log_res','beta_op']}
    def temps(m):return {f'T_{n}':pce.invert(m[k],curve[k],grid) for n,k in [('det','beta_op'),('E','energy'),('site','site'),('corner','corner'),('res','log_res')]}
    res=dict(config={k:v for k,v in vars(a).items() if k!='ops'},rows=[])
    for T0 in a.temperatures:
        dist,rho,m=compare_global(3,.35,2.,T0,a.a_end);glob=m.adiabatic(a.a_end,T0)
        for name,r in [('sector',rho),('global_rank',glob)]:
            x=pce.measures(p,frozen,root(r),a,probe,nb,hf);x.update(temps(x));x.update(T0=T0,ordering=name,trace_distance_sector_vs_global=dist)
            res['rows'].append(x)
            print(f'T0={T0} {name:11s} T_det {x["T_det"]:.3f}  T_E {x["T_E"]:.3f}  diff {x["T_det"]-x["T_E"]:+.3f}  T_site {x["T_site"]:.3f}  '
                  f'T_res {x["T_res"]:.3f}  T_corner {x["T_corner"]:.3f}  (sector vs global trace distance {dist:.3f})',flush=True)
    Path(a.out).write_text(json.dumps(res,indent=1));print('saved',a.out)


if __name__=='__main__':
    main()
