"""Static Gibbs reference on the frozen H(a_end) for the 4x4 history comparison.

For each temperature T on a grid, TPQ vectors filtered with exp(-H(a_end)/2T)
give the Gibbs state of the frozen Hamiltonian. Per vector it stores the norm,
the energy, the observables of history_tpq.observables, and the exact detector
numerators of the `stopped` protocol (same tau, gap, coupling, probe, dt as
history_tpq). The raw Gaussian vectors are the same at every T (common random
numbers), so the curves beta_op(T), E(T), O(T) are smooth in T.

Use: map a history's beta_op (or energy) to a Gibbs temperature, then compare
the other observables with this reference at that temperature.

Run OPENBLAS_NUM_THREADS=1 python3 gibbs_reference_tpq.py --tpq 64 --outdir DIR
"""
import argparse,json,platform,sys,time,hashlib
from pathlib import Path
import numpy as np
from thermal_estimators import tpq
from square_probe import Patch
from matrix_free import make_patch
from large_thermal import clean
from history_tpq import observables,expectations,detector,write_json,load


def frozen(args):
    return make_patch(args.size,args.size,je=args.je,jb=args.jb/args.a_end**2)


def vectors(p,raw_rng_state,count,args):
    obs=observables(p);probe=next(x for x in p.probes if x[0]==args.probe);out={}
    for T in args.temperatures:
        rng=np.random.default_rng();rng.bit_generator.state=raw_rng_state  # same raw vectors at every T
        psi=tpq(p,1/T,count,rng);k=f'T{T:g}'
        out[f'{k}/norm']=np.sum(abs(psi)**2,axis=0)
        out[f'{k}/energy']=np.sum(psi.conj()*p.h_action(0,psi,0),axis=0).real
        out[f'{k}/obs']=expectations(p,psi,obs)
        out[f'{k}/stopped']=np.array(detector(p,psi,0.,args.tau,0.,1.5,args.dt,args.gap,args.coupling,probe)).T
    return out


def estimates(rec,args,obs_names,rng):
    n=len(rec[f'T{args.temperatures[0]:g}/norm'])
    idx=[np.arange(n)]+[rng.integers(0,n,n) for _ in range(args.bootstrap)]
    res={}
    for T in args.temperatures:
        k=f'T{T:g}';rows=[]
        for i in idx:
            w=rec[f'{k}/norm'][i].sum();up,down=rec[f'{k}/stopped'][i].sum(0)/w/args.coupling**2
            rows.append(np.concatenate([[rec[f'{k}/energy'][i].sum()/w,up,down,np.log(down/up)/args.gap],
                                        rec[f'{k}/obs'][i].sum(0)/w]))
        v=np.array(rows)
        res[k]=dict(temperature=T,names=['energy','P_up_per_coupling2','P_down_per_coupling2','beta_operational']+obs_names,
                    estimate=v[0].tolist(),standard_error=v[1:].std(0,ddof=1).tolist())
    return res


def parser():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--size',type=int,default=4);ap.add_argument('--tpq',type=int,default=32)
    ap.add_argument('--batch',type=int,default=4);ap.add_argument('--seed',type=int,default=20261120)
    ap.add_argument('--temperatures',type=float,nargs='+',default=[.8,1.,1.2,1.4,1.6,1.8])
    ap.add_argument('--je',type=float,default=.35);ap.add_argument('--jb',type=float,default=2.)
    ap.add_argument('--a-end',type=float,default=2.)
    ap.add_argument('--tau',type=float,default=4.);ap.add_argument('--gap',type=float,default=2.8)
    ap.add_argument('--coupling',type=float,default=.08);ap.add_argument('--probe',default='plaquette',choices=['plaquette','electric'])
    ap.add_argument('--dt',type=float,default=.04);ap.add_argument('--bootstrap',type=int,default=1000)
    ap.add_argument('--outdir',required=True)
    return ap


def summarize(rec,args,out,seconds,extra=None):
    p=frozen(args);obs_names=[o[0] for o in observables(p)]
    res=dict(config={k:v for k,v in vars(args).items() if k not in ('outdir','bootstrap')},
        vectors=len(rec[f'T{args.temperatures[0]:g}/norm']),**(extra or {}),
        results=estimates(rec,args,obs_names,np.random.default_rng(args.seed+1)),wall_seconds=seconds,
        caveats=['Gibbs state of the frozen H(a_end), not the adiabatic (level-by-level) null.',
                 'TPQ ratio estimator; bootstrap over vectors, shared across temperatures.',
                 'Detector: stopped protocol only (static background), exact numerators.',
                 'One real-time step size.'])
    write_json(out/'gibbs_reference.json',clean(res));print('saved',out/'gibbs_reference.json',flush=True)
    return res


def run(args):
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    p=frozen(args);rng=np.random.default_rng(args.seed)
    config={k:v for k,v in vars(args).items() if k not in ('outdir','bootstrap')}
    src={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest() for f in
         ['gibbs_reference_tpq.py','history_tpq.py','thermal_estimators.py','square_probe.py','large_thermal.py','matrix_free.py']}
    cfg_path=out/'config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text())['config']!=config:
        sys.exit('outdir holds a run with a different config; use a new --outdir')
    write_json(cfg_path,dict(config=config,source_sha256=src,command=sys.argv,python=sys.version,
        numpy=np.__version__,host=platform.node()))
    for b,k in enumerate(range(0,args.tpq,args.batch)):
        count=min(args.batch,args.tpq-k);state=rng.bit_generator.state
        tpq(p,1.,count,rng)  # advance the stream exactly as one draw does, so resume is reproducible
        f=out/f'batch_{b:04d}.npz'
        if f.exists():continue
        rec=vectors(p,state,count,args);np.savez(str(f)+'.tmp.npz',**rec);Path(str(f)+'.tmp.npz').rename(f)
        print('batch',b,round(time.perf_counter()-started),'s',flush=True)
    return summarize(load(out),args,out,time.perf_counter()-started)


def merge(run_dirs,out,bootstrap=None):
    cfgs=[json.loads((Path(d)/'config.json').read_text())['config'] for d in run_dirs]
    strip=lambda c:{k:v for k,v in c.items() if k not in ('seed','tpq','batch')}
    if any(strip(c)!=strip(cfgs[0]) for c in cfgs):sys.exit('runs differ in physics or protocol; refusing to merge')
    seeds=[c['seed'] for c in cfgs]
    if len(set(seeds))!=len(seeds):sys.exit('duplicate seeds; refusing to merge')
    recs=[load(d) for d in run_dirs];rec={k:np.concatenate([r[k] for r in recs]) for k in recs[0]}
    args=argparse.Namespace(**cfgs[0],bootstrap=bootstrap or 1000,outdir=str(out))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    return summarize(rec,args,out,None,dict(merged_from=[dict(path=str(d),seed=s) for d,s in zip(run_dirs,seeds)]))


if __name__=='__main__':
    if sys.argv[1:2]==['merge']:merge(sys.argv[3:],sys.argv[2])
    else:run(parser().parse_args())
