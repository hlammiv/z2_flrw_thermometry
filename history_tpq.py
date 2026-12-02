"""Matched-endpoint FLRW histories with TPQ vectors (no dense Hamiltonian).

Every history reaches the same scale factor a_end with the same expansion rate
H(a_end): h0 = H a_end^q. The same TPQ vectors (common random numbers) are pushed
through every history, so differences between histories have small variance.
A slow matter history (H(a_end) = --reference-hubble) stands in for the
adiabatic null, which needs the full spectrum and is not available beyond 3x3.

Per vector and history it stores the unnormalised expectations at a_end of the
unprobed state, and the exact detector numerators for two protocols:
  during:  sin^2 window of length tau centred on a_end while expansion continues;
  stopped: expansion halts at a_end and the window runs on the frozen H(a_end).

Run OPENBLAS_NUM_THREADS=1 python3 history_tpq.py --size 4 --tpq 64 --outdir DIR
"""
import argparse,json,platform,sys,time,hashlib
from pathlib import Path
import numpy as np
from thermal_estimators import tpq,evolve
from square_probe import Patch
from matrix_free import make_patch,like
from large_thermal import spatial_observables,clean,write_atomic

HISTORY={'dark_energy':0.,'matter':1.5,'radiation':2.}
PROTOCOLS=['during','stopped']


def protocols(args):
    """Detector protocols of a run (runs made before --protocols existed used both)."""
    return list(getattr(args,'protocols',None) or PROTOCOLS)


def run_config(args):
    """Identity of a run; --protocols is recorded only when it differs from the default."""
    c={k:v for k,v in vars(args).items() if k not in ('outdir','bootstrap')}
    if c.get('protocols') in (None,PROTOCOLS):c.pop('protocols',None)
    return c


def time_at(a,h0,q):
    return np.log(a)/h0 if q==0 else (a**q-1)/(q*h0)


def write_json(path,data):
    write_atomic(path,json.dumps(data,indent=1).encode())


def schedule(args):
    out=[(h,HISTORY[h],args.hubble*args.a_end**HISTORY[h]) for h in args.histories]
    if args.reference_hubble:out.append(('slow_matter',1.5,args.reference_hubble*args.a_end**1.5))
    return out


def observables(p):
    """Probe-site observables, then every plaquette and centred Wilson loop."""
    out=list(p.observables);seen={o[1:] for o in out};names={o[0] for o in out}
    for o in spatial_observables(p):
        if o[1:] in seen:continue
        out.append((o[0]+'_centred' if o[0] in names else o[0],)+o[1:])
    return out


def expectations(p,psi,obs):
    return np.array([np.sum(psi.conj()*p.pauli(psi,*o[1:]),axis=0).real for o in obs]).T


def detector(p,psi,t0,t1,h0,q,dt,gap,lam,probe):
    """Exact numerators: excited weight from ground prep, ground weight from excited prep."""
    up=evolve(p,psi,t0,t1,h0,q,dt,gap,lam,probe,0)[:,1,:]
    down=evolve(p,psi,t0,t1,h0,q,dt,gap,lam,probe,1)[:,0,:]
    return np.sum(abs(up)**2,axis=0),np.sum(abs(down)**2,axis=0)


def vectors(p,field,args):
    """All records for one batch of (filtered) TPQ vectors."""
    obs=observables(p);probe=next(x for x in p.probes if x[0]==args.probe)
    frozen=like(p,p.jb/args.a_end**2)   # Patch or FreePatch, same settings as p
    out=dict(norm=np.sum(abs(field)**2,axis=0))
    for name,q,h0 in schedule(args):
        tc=time_at(args.a_end,h0,q);t0=tc-args.tau/2
        if t0<0:   # only the during window needs t >= 0 at its start; stopped-only runs evolve straight to tc
            if 'during' in protocols(args):raise ValueError(f'{name}: window starts before t=0; lower --tau or --hubble')
            t0=0.
        pre=evolve(p,field,0,t0,h0,q,args.dt);end=evolve(p,pre,t0,tc,h0,q,args.dt)
        out[f'{name}/obs']=expectations(p,end,obs)
        out[f'{name}/energy']=np.sum(end.conj()*frozen.h_action(0,end,0),axis=0).real  # <H(a_end)>, unnormalised
        if 'during' in protocols(args):
            out[f'{name}/during']=np.array(detector(p,pre,t0,t0+args.tau,h0,q,args.dt,args.gap,args.coupling,probe)).T
        if 'stopped' in protocols(args):
            out[f'{name}/stopped']=np.array(detector(frozen,end,0.,args.tau,0.,1.5,args.dt,args.gap,args.coupling,probe)).T
    return out


def estimates(rec,args,names,obs_names,rng):
    """Ratio estimators with a common bootstrap over vectors for every history."""
    n=len(rec['norm']);idx=[np.arange(n)]+[rng.integers(0,n,n) for _ in range(args.bootstrap)]
    def stats(i):
        w=rec['norm'][i].sum();row={}
        for h in names:
            o=rec[f'{h}/obs'][i].sum(0)/w
            row[h]=dict(obs=o)
            if f'{h}/energy' in rec:row[h]['energy']=rec[f'{h}/energy'][i].sum()/w
            for mode in protocols(args):
                up,down=rec[f'{h}/{mode}'][i].sum(0)/w/args.coupling**2
                row[h][mode]=np.array([up,down,np.log(down/up)/args.gap])
        return row
    rows=[stats(i) for i in idx];ref=names[-1] if args.reference_hubble else None
    def summary(get):
        v=np.array([get(r) for r in rows]);return dict(estimate=v[0].tolist(),standard_error=v[1:].std(0,ddof=1).tolist())
    keys=['P_up_per_coupling2','P_down_per_coupling2','beta_operational']
    res={}
    for h in names:
        res[h]=dict(observables=dict(names=obs_names,**summary(lambda r:r[h]['obs'])),
            **{mode:dict(names=keys,**summary(lambda r,m=mode:r[h][m])) for mode in protocols(args)})
        if 'energy' in rows[0][h]:res[h]['energy']=summary(lambda r:r[h]['energy'])
        others=[g for g in names if g!=h]
        res[h]['minus']={g:dict(observables=summary(lambda r,g=g:r[h]['obs']-r[g]['obs']),
            **{mode:summary(lambda r,g=g,m=mode:r[h][m][:2]/r[g][m][:2]-1) for mode in protocols(args)}) for g in others}
    return res


def parser():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--size',type=int,default=4);ap.add_argument('--tpq',type=int,default=32)
    ap.add_argument('--batch',type=int,default=4);ap.add_argument('--seed',type=int,default=20261119)
    ap.add_argument('--temperature',type=float,default=1.8);ap.add_argument('--je',type=float,default=.35)
    ap.add_argument('--jb',type=float,default=2.);ap.add_argument('--a-end',type=float,default=2.)
    ap.add_argument('--hubble',type=float,default=.1,help='H at a_end, shared by all histories')
    ap.add_argument('--reference-hubble',type=float,default=.0125,help='slow matter reference; 0 to skip')
    ap.add_argument('--histories',nargs='+',default=list(HISTORY),choices=list(HISTORY))
    ap.add_argument('--tau',type=float,default=4.);ap.add_argument('--gap',type=float,default=2.8)
    ap.add_argument('--coupling',type=float,default=.08);ap.add_argument('--probe',default='plaquette',choices=['plaquette','electric'])
    ap.add_argument('--dt',type=float,default=.04);ap.add_argument('--bootstrap',type=int,default=1000)
    ap.add_argument('--protocols',nargs='+',default=PROTOCOLS,choices=PROTOCOLS,help='detector protocols to run (default both)')
    ap.add_argument('--outdir',required=True)
    return ap


def run(args):
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    p=make_patch(args.size,args.size,je=args.je,jb=args.jb);rng=np.random.default_rng(args.seed)
    config=run_config(args)
    src={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest() for f in
         ['history_tpq.py','thermal_estimators.py','square_probe.py','large_thermal.py','matrix_free.py']}
    cfg_path=out/'config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text())['config']!=config:
        sys.exit('outdir holds a run with a different config; use a new --outdir')
    write_json(cfg_path,dict(config=config,source_sha256=src,command=sys.argv,python=sys.version,
        numpy=np.__version__,host=platform.node()))
    names=[s[0] for s in schedule(args)];obs_names=[o[0] for o in observables(p)]
    for b,k in enumerate(range(0,args.tpq,args.batch)):
        # Draw every batch so the RNG stream is identical on resume.
        field=tpq(p,1/args.temperature,min(args.batch,args.tpq-k),rng)
        f=out/f'batch_{b:04d}.npz'
        if f.exists():continue
        rec=vectors(p,field,args);np.savez(str(f)+'.tmp.npz',**rec);Path(str(f)+'.tmp.npz').rename(f)
        print('batch',b,round(time.perf_counter()-started),'s',flush=True)
    return summarize(load(out),args,out,time.perf_counter()-started)


def load(run_dir):
    files=sorted(Path(run_dir).glob('batch_????.npz'))  # excludes partial .tmp files
    if not files:sys.exit(f'{run_dir}: no completed batches')
    return {k:np.concatenate([np.load(f)[k] for f in files]) for k in np.load(files[0]).files}


def summarize(rec,args,out,seconds,extra=None):
    p=make_patch(args.size,args.size,je=args.je,jb=args.jb)
    names=[s[0] for s in schedule(args)];obs_names=[o[0] for o in observables(p)]
    res=dict(config=run_config(args),
        histories={n:dict(q=q,h0=h0) for n,q,h0 in schedule(args)},vectors=len(rec['norm']),**(extra or {}),
        results=estimates(rec,args,names,obs_names,np.random.default_rng(args.seed+1)),
        wall_seconds=seconds,
        caveats=['TPQ ratio estimator; errors are a bootstrap over vectors shared by all histories.',
                 'slow_matter is a slow-ramp stand-in for the adiabatic null, not the null itself.',
                 'Detector numerators are exact (no shot noise) at finite coupling.',
                 'One real-time step size.'])
    write_json(out/'history_tpq.json',clean(res));print('saved',out/'history_tpq.json',flush=True)
    return res


def merge(run_dirs,out,bootstrap=None):
    """Concatenate independent-seed runs whose configs agree except for seed and tpq."""
    cfgs=[json.loads((Path(d)/'config.json').read_text())['config'] for d in run_dirs]
    strip=lambda c:{k:v for k,v in c.items() if k not in ('seed','tpq','batch')}
    if any(strip(c)!=strip(cfgs[0]) for c in cfgs):sys.exit('runs differ in physics or protocol; refusing to merge')
    seeds=[c['seed'] for c in cfgs]
    if len(set(seeds))!=len(seeds):sys.exit('duplicate seeds; refusing to merge')
    recs=[load(d) for d in run_dirs]
    if len({frozenset(r) for r in recs})>1:sys.exit('runs record different fields (e.g. energy); refusing to merge')
    rec={k:np.concatenate([r[k] for r in recs]) for k in recs[0]}
    args=argparse.Namespace(**cfgs[0],bootstrap=bootstrap or 1000,outdir=str(out))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    return summarize(rec,args,out,None,dict(merged_from=[dict(path=str(d),seed=s,vectors=len(r['norm']))
        for d,s,r in zip(run_dirs,seeds,recs)]))


if __name__=='__main__':
    if sys.argv[1:2]==['merge']:
        # python3 history_tpq.py merge OUT RUN_DIR...
        merge(sys.argv[3:],sys.argv[2])
    else:
        run(parser().parse_args())
