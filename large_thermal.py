"""Streaming TPQ / open-path EPoQ driver, no dense Hamiltonian or POVM.

This is a finite-budget experiment driver, not by itself a precision physics
run. Independent chain IDs and complete per-sample records are preserved.

Outputs go to --outdir (default: beside this file). Every evolved batch is
checkpointed together with the random-generator states, so `--resume`
continues an interrupted run and reproduces the uninterrupted records exactly.
A manifest records the configuration, source hashes, versions and machine load.
"""
import argparse
import hashlib
import json
import os
import pickle
import platform
import socket
import sys
import time
from pathlib import Path
import numpy as np
import scipy
from square_probe import Patch
from thermal_estimators import (tpq,evolve,joint_probabilities,EuclideanSampler,
    MagneticEuclideanSampler,summarize,sample_joint,chain_diagnostics)

ROOT=Path(__file__).resolve().parent
# Exponent convention of cosmology_scan.scale: a=(1+q*H0*t)**(1/q), q=0 is exp.
HISTORY={'dark_energy':0.,'matter':1.5,'radiation':2.}
# Arguments that do not define the sampled target or the random stream.
NOT_IDENTITY=('outdir','resume','overwrite','bootstrap','stop_after','backend')
# Arguments that may differ between runs that are merged as one sample.
MERGE_FREE=NOT_IDENTITY+('seed','tpq','chains','batch')


def parser():
    ap=argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--size',type=int,default=4)
    ap.add_argument('--tpq',type=int,default=32);ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--chains',type=int,default=16);ap.add_argument('--draws',type=int,default=4)
    ap.add_argument('--thin',type=int,default=100);ap.add_argument('--burn',type=int,default=4000)
    ap.add_argument('--slices',type=int,default=16);ap.add_argument('--shots',type=int,default=2000)
    ap.add_argument('--bootstrap',type=int,default=1000);ap.add_argument('--seed',type=int,default=20261027)
    ap.add_argument('--basis',choices=['electric','magnetic'],default='electric')
    ap.add_argument('--steps',type=float,nargs='+',default=[.08,.04,.02])
    # Physics and detector protocol; defaults are the original pilot values.
    ap.add_argument('--temperature',type=float,default=1.8,help='initial Gibbs temperature')
    ap.add_argument('--je',type=float,default=.35);ap.add_argument('--jb',type=float,default=2.)
    ap.add_argument('--history',choices=sorted(HISTORY),default='matter')
    ap.add_argument('--h0',type=float,default=.2,help='initial Hubble rate')
    ap.add_argument('--detector-start',type=float,default=.5)
    ap.add_argument('--detector-stop',type=float,default=1.5)
    ap.add_argument('--gap',type=float,default=2.8);ap.add_argument('--coupling',type=float,default=.08)
    ap.add_argument('--probe',choices=['plaquette','electric'],default='plaquette')
    # Run management.
    ap.add_argument('--outdir',default=None,help='output directory (default: beside this script)')
    ap.add_argument('--resume',action='store_true',help='continue from an existing checkpoint')
    ap.add_argument('--overwrite',action='store_true',help='replace an existing completed result')
    ap.add_argument('--stop-after',type=int,default=None,
                    help='exit after this many evolved batches in this session (tests resume)')
    ap.add_argument('--backend',choices=['cpu','gpu'],default='cpu',help='gpu: evolve and read out with CuPy (gpu_large_thermal.py)')
    return ap


def full_config(config):
    """Fill fields absent from records written before they were arguments."""
    out=vars(parser().parse_args([]));out.update(config);return out


def identity(config,exclude=NOT_IDENTITY):
    return {k:v for k,v in sorted(full_config(config).items()) if k not in exclude}


def spatial_observables(p):
    obs=[]
    for y in range(p.ny):
        for x in range(p.nx):obs.append((f'plaquette_{x}_{y}',1<<(x+p.nx*y),0))
    for side in range(2,min(p.nx,p.ny)+1):
        x0=(p.nx-side)//2;y0=(p.ny-side)//2
        mask=sum(1<<(x+p.nx*y) for y in range(y0,y0+side) for x in range(x0,x0+side))
        obs.append((f'Wilson_{side}x{side}',mask,0))
    return obs


def evaluate(p,field,dt,shots,rng,c=None):
    c=full_config(c or {})
    h0,q,t0,t1=c['h0'],HISTORY[c['history']],c['detector_start'],c['detector_stop']
    probe=next(x for x in p.probes if x[0]==c['probe'])
    norm=np.sum(abs(field)**2,axis=0)
    pre=evolve(p,field,0,t0,h0,q,dt)
    cols=[norm];exact=[norm]
    for s in [0,1]:
        out=evolve(p,pre,t0,t1,h0,q,dt,c['gap'],c['coupling'],probe,s)
        probs=joint_probabilities(p,out,p.observables[2])
        exact.extend(probs.T)
        cols.extend((norm[:,None]*sample_joint(probs/norm[:,None],shots,rng)).T)
    # Unprobed spatial expectations isolate evolution physics from disturbance.
    zero=evolve(p,pre,t0,t1,h0,q,dt)
    spatial=np.array([np.sum(zero.conj()*p.pauli(zero,*o[1:]),axis=0).real for o in spatial_observables(p)]).T
    return np.array(cols).T,np.array(exact).T,spatial


def epoq_states(p,batch,basis):
    """Plus/minus boundary-pair superpositions in the simulator basis."""
    i,j=batch.T;diag=i==j;n=len(batch)
    plus=np.zeros((p.d,n),complex);minus=plus.copy()
    plus[i,np.arange(n)]=1/np.sqrt(2);plus[j,np.arange(n)]+=1/np.sqrt(2)
    minus[i,np.arange(n)]=1/np.sqrt(2);minus[j,np.arange(n)]-=1/np.sqrt(2)
    plus[:,diag]=0;minus[:,diag]=0
    plus[i[diag],np.flatnonzero(diag)]=1;minus[i[diag],np.flatnonzero(diag)]=1
    if basis=='magnetic':
        # Rotate the simple magnetic-basis superpositions into our
        # fixed electric-cycle simulator basis; local Hadamards only.
        for bit,perm in enumerate(p.perms):
            plus=(p.z[bit,:,None]*plus+plus[perm])/np.sqrt(2)
            minus=(p.z[bit,:,None]*minus+minus[perm])/np.sqrt(2)
    return plus,minus,diag


def summarize_stage(stored,dt,gap,bootstrap,seed):
    """Summaries for one real-time step from retained records.

    EPoQ arrays are (draw, chain, column); whole independent chains are the
    resampling units. Used by both the driver and merge_records.py.
    """
    row=dict(dt=dt,TPQ=summarize(stored[f'TPQ_dt{dt}'],gap,bootstrap,seed),
             TPQ_exact=summarize(stored[f'TPQ_exact_dt{dt}'],gap,bootstrap,seed))
    er=stored[f'EPoQ_dt{dt}'];ee=stored[f'EPoQ_exact_dt{dt}']
    row['EPoQ']=summarize(er.mean(axis=0),gap,bootstrap,seed)
    row['EPoQ_exact']=summarize(ee.mean(axis=0),gap,bootstrap,seed)
    row['EPoQ_chain_diagnostics']=dict(
        note='Retained draws only; burn-in traces are not stored. Signed numerators, exact readout.',
        numerator_up=chain_diagnostics(ee[:,:,3:5].sum(axis=2)),
        numerator_down=chain_diagnostics(ee[:,:,5:7].sum(axis=2)))
    return row


def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def write_atomic(path,data):
    tmp=Path(str(path)+'.tmp');tmp.write_bytes(data);os.replace(tmp,path)


def machine():
    return dict(host=socket.gethostname(),cpus=os.cpu_count(),load_average=list(os.getloadavg()),
                time=time.strftime('%Y-%m-%dT%H:%M:%S%z'))


def stem_for(args):
    outdir=Path(args.outdir) if args.outdir else ROOT
    suffix='' if args.basis=='electric' else '_magnetic'
    return outdir/f'large_thermal_{args.size}x{args.size}{suffix}'


def run(args):
    started=time.perf_counter();ident=identity(vars(args));beta=1/args.temperature
    path=stem_for(args);path.parent.mkdir(parents=True,exist_ok=True)
    result=path.with_suffix('.json');ckpath=Path(str(path)+'_checkpoint.pkl')
    manifest_path=Path(str(path)+'_manifest.json')
    if result.exists() and not args.overwrite and args.outdir:
        raise SystemExit(f'{result} exists; choose a new --outdir or pass --overwrite')
    state=None
    if ckpath.exists():
        if not args.resume:raise SystemExit(f'{ckpath} exists; pass --resume or remove it')
        state=pickle.loads(ckpath.read_bytes())
        if state['identity']!=ident:
            diff={k:(state['identity'].get(k),ident.get(k)) for k in ident if state['identity'].get(k)!=ident.get(k)}
            raise SystemExit(f'checkpoint configuration differs (checkpoint, requested): {diff}')
    session=dict(command=sys.argv,start=machine(),resumed=state is not None)
    if state is None:
        manifest=dict(config=vars(args),identity=ident,
            source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(ROOT.glob('*.py'))},
            versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
            sessions=[session])
    else:
        manifest=json.loads(manifest_path.read_text());manifest['sessions'].append(session)
    write_atomic(manifest_path,(json.dumps(clean(manifest),indent=2)+'\n').encode())

    p=Patch(args.size,args.size,je=args.je,jb=args.jb)
    if getattr(args,'backend','cpu')=='gpu':
        from gpu_large_thermal import GpuEvaluate;ev=GpuEvaluate(p)
    else:ev=evaluate
    if state is None:
        rng=np.random.default_rng(args.seed)
        sampler_class=MagneticEuclideanSampler if args.basis=='magnetic' else EuclideanSampler
        sampler=sampler_class(p,beta,args.slices,args.chains,rng)
        for _ in range(args.burn):sampler.sweep()
        pairs=[]
        for _ in range(args.draws):
            for _ in range(args.thin):sampler.sweep()
            pairs.append(sampler.pairs())
        state=dict(identity=ident,pairs=np.array(pairs),stages={},elapsed=0.) # draw, chain, i/j
    pairs=state['pairs'];flat=pairs.reshape(-1,2);stored={'boundary_pairs':pairs};rows=[]
    evolved=0

    earlier=state['elapsed']

    def save():
        state['elapsed']=earlier+time.perf_counter()-started
        write_atomic(ckpath,pickle.dumps(state))

    def stop_check():
        nonlocal evolved
        evolved+=1
        if args.stop_after is not None and evolved>=args.stop_after:
            raise SystemExit(f'stopped after {evolved} batches (--stop-after); checkpoint saved')
    save()
    for dt in args.steps:
        print('dt',dt,flush=True)
        st=state['stages'].setdefault(str(dt),dict(tpq=[],epoq=[],trng=None,noise=None))
        # Reset seed for common random TPQ vectors across step refinements.
        trng=np.random.default_rng(args.seed+1);noise=np.random.default_rng(args.seed+2)
        if st['noise'] is not None:
            trng.bit_generator.state=st['trng'];noise.bit_generator.state=st['noise']
        def done(kind,value):
            st[kind].append(value);st['trng']=trng.bit_generator.state;st['noise']=noise.bit_generator.state
            save();stop_check()
        for b,k in enumerate(range(0,args.tpq,args.batch)):
            if b<len(st['tpq']):continue
            field=tpq(p,beta,min(args.batch,args.tpq-k),trng)
            done('tpq',ev(p,field,dt,args.shots,noise,vars(args)))
        for b,k in enumerate(range(0,len(flat),args.batch)):
            if b<len(st['epoq']):continue
            plus,minus,diag=epoq_states(p,flat[k:k+args.batch],args.basis)
            rp,ep,_=ev(p,plus,dt,args.shots,noise,vars(args))
            rm,em,_=ev(p,minus,dt,args.shots,noise,vars(args))
            r=.5*(rp-rm);e=.5*(ep-em);r[diag]=rp[diag];e[diag]=ep[diag]
            r[:,0]=diag;e[:,0]=diag;done('epoq',(r,e))
        stored[f'TPQ_dt{dt}']=np.concatenate([x[0] for x in st['tpq']])
        stored[f'TPQ_exact_dt{dt}']=np.concatenate([x[1] for x in st['tpq']])
        stored[f'TPQ_spatial_dt{dt}']=np.concatenate([x[2] for x in st['tpq']])
        stored[f'EPoQ_dt{dt}']=np.concatenate([x[0] for x in st['epoq']]).reshape(args.draws,args.chains,-1)
        stored[f'EPoQ_exact_dt{dt}']=np.concatenate([x[1] for x in st['epoq']]).reshape(args.draws,args.chains,-1)
        rows.append(summarize_stage(stored,dt,args.gap,args.bootstrap,args.seed))
    matching=flat[:,0]==flat[:,1]
    out=dict(config=vars(args),geometry=p.validate_geometry(),rows=rows,
        spatial_observables=[o[0] for o in spatial_observables(p)],
        matching_endpoints=int(np.sum(matching)),sampled_pairs=len(flat),
        matching_chain_diagnostics=chain_diagnostics(matching.reshape(pairs.shape[:2])),
        wall_seconds=earlier+time.perf_counter()-started,
        caveats=['Unequal budgets, one expansion history, short detector window.',
        'EPoQ initial state has finite Euclidean step beta/slices; not extrapolated here.',
        'Few independent chains cannot establish asymptotic confidence coverage.',
        'Spatial data are unprobed expectations; no equilibrium spatial baseline yet.',
        'TPQ filter uses expm_multiply; dense exact validation is provided on 2x2 only.',
        'Wall time depends on machine load; see the manifest for load averages.',
        'No precise continuum-temperature, thermalization, speedup or phase-transition claim.'])
    write_atomic(result,(json.dumps(clean(out),indent=2)+'\n').encode())
    np.savez_compressed(str(path)+'_records.npz',**stored)
    manifest['sessions'][-1]['end']=machine();manifest['wall_seconds']=out['wall_seconds']
    write_atomic(manifest_path,(json.dumps(clean(manifest),indent=2)+'\n').encode())
    ckpath.unlink()
    print('saved',path,'seconds',out['wall_seconds'],flush=True)
    return out


if __name__=='__main__':
    run(parser().parse_args())
