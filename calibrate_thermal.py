"""Repeated independent experiments; coverage diagnostics, not an assumed guarantee."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import hadamard
from square_probe import Patch
from compare_thermal import reference
from thermal_estimators import epoq_records,tpq_records,summarize

def binomial_interval(k,n):
    # Wilson score interval for uncertainty ON measured coverage/resolution rate.
    if not n:return [None,None]
    z=1.959963984540054;p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(mid-half),float(mid+half)]

def run(args):
    p=Patch(args.size,args.size,jb=2.);e,v=np.linalg.eigh(p.dense_h())
    root=(v*np.exp(-(e-e.min())/3.6))@v.conj().T
    rho=root@root;rho=rho.real/np.trace(rho).real
    bs,truth=reference(p,rho,.2,.04);rng=np.random.default_rng(args.seed)
    rows=[]
    for name in ['EPoQ_electric','EPoQ_magnetic','TPQ']:
        print(name,flush=True)
        if name.startswith('EPoQ'):
            h=hadamard(p.d)/np.sqrt(p.d) if name.endswith('magnetic') else np.eye(p.d)
            r=h@rho@h.T;weights=np.maximum(r,0).ravel();weights/=weights.sum()
            b=[np.array([h@bb@h.T for bb in setting]) for setting in bs]
        hits=[];valids=[];est=[]
        for k in range(args.replicates):
            if name.startswith('EPoQ'):
                ix=rng.choice(p.d**2,size=args.pairs,p=weights)
                pairs=np.array(np.unravel_index(ix,(p.d,p.d))).T
                rec=epoq_records(b,pairs,args.shots,rng)
            else:
                z=(rng.normal(size=(p.d,args.tpq))+1j*rng.normal(size=(p.d,args.tpq)))/np.sqrt(2*p.d)
                rec=tpq_records(bs,root@z,args.shots,rng)
            s=summarize(rec,2.8,args.bootstrap,args.seed+k)
            ci=np.array(s['ci95']);valid=np.isfinite(ci).all(axis=0)
            hits.append(valid&(np.array(truth)>=ci[0])&(np.array(truth)<=ci[1]));valids.append(valid);est.append(s['estimate'])
        hits=np.array(hits);valids=np.array(valids)
        rows.append(dict(method=name,finite_interval_fraction=valids.mean(axis=0).tolist(),
            finite_and_covering_fraction=hits.mean(axis=0).tolist(),
            coverage_among_finite_intervals=np.divide(hits.sum(axis=0),valids.sum(axis=0),out=np.full(4,np.nan),where=valids.sum(axis=0)>0).tolist(),
            finite_and_covering_fraction_ci95=[binomial_interval(k,args.replicates) for k in hits.sum(axis=0)],
            rmse=np.sqrt(np.nanmean((np.array(est)-truth)**2,axis=0)).tolist(),
            experiment_estimates=est,finite_intervals=valids.tolist(),covered=hits.tolist()))
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,list):return [clean(v) for v in x]
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    path=Path(__file__).resolve().parent/f'thermal_coverage_{args.size}x{args.size}.json'
    path.write_text(json.dumps(clean(dict(config=vars(args),truth=truth,rows=rows,
        caveat='Pointwise pilot calibration at one history/window. Conditional coverage among finite intervals is selection-dependent; unresolved results reported separately. Unequal budgets.')),indent=2)+'\n')
    print('saved',path,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--size',type=int,default=3)
    ap.add_argument('--pairs',type=int,default=8192);ap.add_argument('--tpq',type=int,default=128)
    ap.add_argument('--shots',type=int,default=2000);ap.add_argument('--bootstrap',type=int,default=300)
    ap.add_argument('--replicates',type=int,default=100);ap.add_argument('--seed',type=int,default=20261030)
    run(ap.parse_args())
