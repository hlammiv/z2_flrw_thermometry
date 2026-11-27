"""How EPoQ and TPQ precision depend on ensemble samples and circuit shots.

Dense 3x3 oracle with iid boundary-pair sampling (no Markov chain), at the
matter-history checkpoint used by calibrate_thermal.py. For every budget the
experiment is repeated independently and the spread of the point estimates
about the exact value is recorded. No bootstrap is involved. A fit
variance = A/samples + B/(samples*shots) separates ensemble-sampling error
from shot noise. shots=0 means exact circuit probabilities.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.linalg import hadamard
from square_probe import Patch
from compare_thermal import reference
from thermal_estimators import epoq_records,tpq_records,summarize

NAMES=['P_up','P_down','Wilson_2x2','beta_operational']


def estimate(rec,gap):
    return np.array(summarize(rec,gap,bootstrap=2)['estimate'],float)


def run(args):
    started=time.perf_counter();gap=2.8
    p=Patch(args.size,args.size,jb=2.);e,v=np.linalg.eigh(p.dense_h())
    root=(v*np.exp(-(e-e.min())/3.6))@v.conj().T
    rho=root@root;rho=rho.real/np.trace(rho).real
    bs,truth=reference(p,rho,.2,.04);truth=np.array(truth);rng=np.random.default_rng(args.seed)
    methods={}
    for basis in args.bases:
        h=hadamard(p.d)/np.sqrt(p.d) if basis=='magnetic' else np.eye(p.d)
        r=h@rho@h.T;weights=np.maximum(r,0).ravel();weights/=weights.sum()
        methods['EPoQ_'+basis]=dict(weights=weights,effects=[np.array([h@bb@h.T for bb in s]) for s in bs],
            matching_probability=float(np.trace(r)/np.maximum(r,0).sum()),sizes=args.pairs,circuits_per_sample=4)
    methods['TPQ']=dict(sizes=args.tpq,circuits_per_sample=2)
    cells=[]
    for name,m in methods.items():
        for size in m['sizes']:
            for shots in args.shots:
                est=[]
                for _ in range(args.replicates):
                    if name=='TPQ':
                        z=(rng.normal(size=(p.d,size))+1j*rng.normal(size=(p.d,size)))/np.sqrt(2*p.d)
                        rec=tpq_records(bs,root@z,shots or None,rng)
                    else:
                        ix=rng.choice(p.d**2,size=size,p=m['weights'])
                        pairs=np.array(np.unravel_index(ix,(p.d,p.d))).T
                        rec=epoq_records(m['effects'],pairs,shots or None,rng)
                    est.append(estimate(rec,gap))
                est=np.array(est);ok=np.isfinite(est);err=np.where(ok,est-truth,np.nan)
                with np.errstate(invalid='ignore'):
                    rmse=np.sqrt(np.nanmean(err**2,axis=0));bias=np.nanmean(err,axis=0)
                cells.append(dict(method=name,samples=size,shots=shots,
                    circuit_shots=size*m['circuits_per_sample']*shots,
                    resolved_fraction=ok.mean(axis=0).tolist(),rmse_among_resolved=rmse.tolist(),
                    bias_among_resolved=bias.tolist(),
                    # Negative or zero transition numerators give no beta; count them, do not hide them.
                    relative_rmse=(rmse/abs(truth)).tolist()))
                print(name,size,shots,'resolved beta',ok[:,3].mean(),'rel rmse',np.round(rmse/abs(truth),3),flush=True)
    fits={}
    for name in methods:
        rows=[c for c in cells if c['method']==name and c['shots']>0]
        exact=[c for c in cells if c['method']==name and c['shots']==0]
        fits[name]={}
        for j,metric in enumerate(NAMES[:3]): # linear estimators only; beta is a ratio
            use=[c for c in rows+exact if c['resolved_fraction'][j]==1]
            if len(use)<3:continue
            x=np.array([[1/c['samples'],1/(c['samples']*c['shots']) if c['shots'] else 0.] for c in use])
            y=np.array([c['rmse_among_resolved'][j]**2 for c in use])
            w=1/y;coef,*_=np.linalg.lstsq(x*w[:,None],y*w,rcond=None)
            fits[name][metric]=dict(ensemble_A=float(coef[0]),shot_B=float(coef[1]),
                shots_where_equal=float(coef[1]/coef[0]) if coef[0]>0 else None,
                max_relative_misfit=float(np.max(abs(x@coef-y)/y)))
    out=dict(config=vars(args),names=NAMES,truth=truth.tolist(),
        matching_probability={k:m['matching_probability'] for k,m in methods.items() if 'matching_probability' in m},
        cells=cells,variance_fits=fits,wall_seconds=time.perf_counter()-started,
        caveats=['iid boundary-pair oracle; correlated Euclidean chains are not tested here.',
        'One lattice (3x3), history (matter, H0=.2) and detector window (t=1 to 3).',
        'RMSE is over replicates with a defined estimate; resolved_fraction reports the rest.',
        'Variance fit assumes mean squared error is variance; check bias_among_resolved.',
        'Shot counts omit state-preparation cost.'])
    outdir=Path(args.outdir);outdir.mkdir(parents=True,exist_ok=True)
    path=outdir/f'epoq_budget_scan_{args.size}x{args.size}.json'
    if path.exists():raise SystemExit(f'{path} exists; choose a new --outdir')
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,list):return [clean(v) for v in x]
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    path.write_text(json.dumps(clean(out),indent=2)+'\n');print('saved',path,flush=True)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--size',type=int,default=3)
    ap.add_argument('--pairs',type=int,nargs='+',default=[512,2048,8192,32768])
    ap.add_argument('--tpq',type=int,nargs='+',default=[32,128,512])
    ap.add_argument('--shots',type=int,nargs='+',default=[500,2000,8000,32000,0])
    ap.add_argument('--bases',nargs='+',choices=['electric','magnetic'],default=['magnetic','electric'])
    ap.add_argument('--replicates',type=int,default=200);ap.add_argument('--seed',type=int,default=20261117)
    ap.add_argument('--outdir',required=True)
    run(ap.parse_args())
