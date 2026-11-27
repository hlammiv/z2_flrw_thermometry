"""4x4 rate scan: history departures from the exact adiabatic null versus H(a_end).

Pairs the H = 0.1 run (local s00, which also carries the slow matter reference at
H = 0.0125) with the Lenore H = 0.05 and 0.025 runs: same seed, so the same TPQ
vectors (checked through the stored norms). Bootstrap resamples vectors jointly
across rates; the null observables are exact, the null detector is sampled
(independent vectors, resampled separately).
Run from research/:
  OPENBLAS_NUM_THREADS=1 python3 rate_scan_4x4.py --out ../results/local_20261120/rate_scan_4x4.json
"""
import argparse,json
from pathlib import Path
import numpy as np
import history_tpq
from large_thermal import clean

R=Path(__file__).resolve().parent.parent/'results'
KEY=['plaquette','electric','Wilson_2x2','Y_center','Wilson_2x2_centred','Wilson_3x3']


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--runs',nargs='+',default=[str(R/'local_20261119/history_tpq_4x4/s00'),
        str(R/'lenore_20261117/history_tpq_4x4_rate/H0.05/s00'),str(R/'lenore_20261117/history_tpq_4x4_rate/H0.025/s00')])
    ap.add_argument('--null',default=str(R/'lenore_20261117/sector_adiabatic_4x4'))
    ap.add_argument('--bootstrap',type=int,default=1000);ap.add_argument('--out',required=True)
    a=ap.parse_args()
    runs=[(json.loads((Path(d)/'config.json').read_text())['config'],history_tpq.load(d)) for d in a.runs]
    for c,r in runs[1:]:
        if not np.allclose(r['norm'],runs[0][1]['norm'],rtol=1e-12):raise SystemExit('runs are not paired')
    null=json.loads((Path(a.null)/'sector_adiabatic.json').read_text());nrec=dict(np.load(Path(a.null)/'adiabatic_records.npz'))
    names=null['exact']['names'];nobs=np.array(null['exact']['estimate']);lam2=runs[0][0]['coupling']**2
    points=[]   # (label, H, history, run index)
    for i,(c,r) in enumerate(runs):
        for h in c['histories']:points.append((f'{h}@{c["hubble"]:g}',c['hubble'],h,i))
        if c['reference_hubble']:points.append((f'slow_matter@{c["reference_hubble"]:g}',c['reference_hubble'],'slow_matter',i))
    n=len(runs[0][1]['norm']);nn=len(nrec['norm']);rng=np.random.default_rng(13)
    reps=[(np.arange(n),np.arange(nn))]+[(rng.integers(0,n,n),rng.integers(0,nn,nn)) for _ in range(a.bootstrap)]
    rows=[]
    for i,j in reps:
        w=nrec['norm'][j].sum();nd=nrec['stopped'][j].sum(0)/w/lam2;row={}
        for lab,H,h,k in points:
            r=runs[k][1];wt=r['norm'][i].sum()
            o=r[f'{h}/obs'][i].sum(0)/wt;d=r[f'{h}/stopped'][i].sum(0)/wt/lam2;dd=r[f'{h}/during'][i].sum(0)/wt/lam2
            row[lab]=dict(minus_null=o-nobs,log_stopped_vs_null=np.log(d/nd),during=dd,stopped=d,
                          energy=(r[f'{h}/energy'][i].sum()/wt if f'{h}/energy' in r else np.nan))
        rows.append(row)
    res={}
    for lab,H,h,k in points:
        res[lab]=dict(H=H,history=h)
        for f in rows[0][lab]:
            v=np.array([np.atleast_1d(r[lab][f]) for r in rows],dtype=float)
            res[lab][f]=dict(estimate=v[0].tolist(),standard_error=np.std(v[1:],0,ddof=1).tolist())
        m=np.array(res[lab]['minus_null']['estimate']);e=np.array(res[lab]['minus_null']['standard_error'])
        res[lab]['beyond_3sigma']=int(np.sum(abs(m)>3*e))
    out=dict(inputs=vars(a),vectors=dict(history=n,null=nn),observable_names=names,results=res,
             caveats=['Same TPQ vectors at every rate (paired); errors are history-vector bootstrap plus independent null-detector bootstrap.',
                      'One seed (56 vectors) per rate; the H = 0.1 run is s00 of the 4-seed set.'])
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(clean(out),indent=1))
    ix=[names.index(x) for x in KEY]
    print(f'{"point":22s}'+''.join(f'{x[:12]:>16s}' for x in KEY)+'   >3sig  lnPup/null   lnPdown/null')
    for lab,*_ in sorted(points,key=lambda p:(p[2],-p[1])):
        m=res[lab]['minus_null'];l=res[lab]['log_stopped_vs_null']
        print(f'{lab:22s}'+''.join(f'{m["estimate"][q]:+8.4f}({m["standard_error"][q]:.4f})' for q in ix)+
              f'   {res[lab]["beyond_3sigma"]:2d}/{len(names)}  {l["estimate"][0]:+.3f}({l["standard_error"][0]:.3f})  {l["estimate"][1]:+.3f}({l["standard_error"][1]:.3f})')
    print('saved',a.out)


if __name__=='__main__':
    main()
