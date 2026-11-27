"""Reproducible EPoQ/TPQ comparison with exact reference and uncertainty records.
OPENBLAS_NUM_THREADS=1 python3 research/compare_thermal.py --size 3
Dense oracle comparisons deliberately restricted to <=3x3.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from square_probe import Patch
from thermal_estimators import (tpq,evolve,effects,epoq_records,tpq_records,
    summarize,EuclideanSampler,transfer_density)

ROOT=Path(__file__).resolve().parent


def reference(p,rho,h0,dt,lam=.08,duration=2.,gap=2.8):
    state=evolve(p,np.eye(p.d,dtype=complex),0,1,h0,1.5,dt)
    bs=[effects(p,evolve(p,state,1,1+duration,h0,1.5,dt,gap,lam,p.probes[0],s),p.observables[2]) for s in [0,1]]
    values=np.concatenate([[1.],*[np.einsum('ij,kji->k',rho,b).real/np.trace(rho) for b in bs]])
    result=summarize(np.tile(values,(2,1)),gap,bootstrap=2)['estimate']
    return bs,result


def run(args):
    if args.size>3:raise ValueError('Dense oracle limited to <=3; use large_thermal.py')
    p=Patch(args.size,args.size,jb=2.);beta=1/1.8;rng=np.random.default_rng(args.seed)
    e,v=np.linalg.eigh(p.dense_h());rho=(v*np.exp(-beta*(e-e.min())))@v.conj().T
    rho=rho.real;rho/=np.trace(rho);root=(v*np.exp(-beta*(e-e.min())/2))@v.conj().T
    weights=np.maximum(rho,0).ravel();weights/=weights.sum()
    sampled=rng.choice(p.d*p.d,size=args.pairs,p=weights)
    pairs=np.array(np.unravel_index(sampled,(p.d,p.d))).T
    vec=tpq(p,beta,args.tpq,rng)
    rows=[];stored={};start=time.perf_counter()
    for h0 in [0.,.2,.8]:
        print('oracle',args.size,h0,flush=True)
        bs,truth=reference(p,rho,h0,.04)
        refinement=[truth]
        for dt in [.02,.01]:refinement.append(reference(p,rho,h0,dt)[1])
        ref=np.array(refinement)
        # Signed shift is evidence, not a rigorous bound. Compare successive changes.
        step_ratio=np.divide(abs(ref[0]-ref[1]),abs(ref[1]-ref[2]),out=np.full(4,np.nan),where=abs(ref[1]-ref[2])>1e-14)
        row=dict(H0=h0,exact_dt004=truth,dt_values=[.04,.02,.01],refinement=refinement,
                 step_difference_ratio=step_ratio.tolist(),systematic_shift_dt004_to001=(ref[0]-ref[2]).tolist(),estimators={})
        for name in ['EPoQ_iid_oracle','TPQ']:
            for shots in [None,args.shots]:
                rec=epoq_records(bs,pairs,shots,rng) if name.startswith('EPoQ') else tpq_records(bs,vec,shots,rng)
                key=name+('_exact_measurement' if shots is None else '_shot_measurement')
                stored[f'{h0}_{key}']=rec
                row['estimators'][key]=summarize(rec,2.8,args.bootstrap,args.seed)
        # Probe systematics kept separate from statistical uncertainty and dt error.
        row['probe_checks']={}
        for lam in [.04,0.]:
            row['probe_checks'][str(lam)]=reference(p,rho,h0,.04,lam=lam)[1]
        row['window_duration4']=reference(p,rho,h0,.04,duration=4.)[1]
        rows.append(row)
    # Real open-Euclidean Monte Carlo, independent chains retained separately.
    # Compare to its OWN finite-epsilon transfer target to separate MC and discretization.
    h0=.2;bs,truth=reference(p,rho,h0,.04)
    paths=[]
    for slices in [8,16,32]:
        print('Euclidean sampler',slices,flush=True)
        r=transfer_density(p,beta,slices);r/=np.trace(r)
        target=reference(p,r,h0,.04)[1]
        sampler=EuclideanSampler(p,beta,slices,args.chains,rng)
        for _ in range(args.burn):sampler.sweep()
        records=[]
        for k in range(args.draws):
            for _ in range(args.thin):sampler.sweep()
            records.append(epoq_records(bs,sampler.pairs(),None,rng))
        records=np.array(records) # draw, independent chain, metric
        stored[f'path_M{slices}']=records
        chain_means=records.mean(axis=0)
        halves=[summarize(part.mean(axis=0),2.8,args.bootstrap,args.seed) for part in np.array_split(records,2)]
        paths.append(dict(slices=slices,finite_slice_target=target,
            euclidean_shift_from_exact=(np.array(target)-truth).tolist(),
            summary=summarize(chain_means,2.8,args.bootstrap,args.seed),halves=halves,
            matching_endpoints=int(records[:,:,0].sum()),
            caveat='Intervals resample independent chain means. Burn-in bias is not covered; compare halves and independent starts.'))
    # Repeated-experiment coverage calibration on affordable 2x2 oracle.
    cp=Patch(2,2,jb=2.);ee,vv=np.linalg.eigh(cp.dense_h())
    rr=(vv*np.exp(-beta*(ee-ee.min())))@vv.conj().T;rr=rr.real;rr/=np.trace(rr)
    cb,ct=reference(cp,rr,.2,.04);ww=np.maximum(rr,0).ravel();ww/=ww.sum()
    cr=(vv*np.exp(-beta*(ee-ee.min())/2))@vv.conj().T
    coverage={}
    for method in ['EPoQ','TPQ']:
        hits=[];valids=[];estimates=[]
        for k in range(args.replicates):
            if method=='EPoQ':
                ix=rng.choice(cp.d**2,size=1024,p=ww);pr=np.array(np.unravel_index(ix,(cp.d,cp.d))).T
                rec=epoq_records(cb,pr,args.shots,rng)
            else:
                z=(rng.normal(size=(cp.d,64))+1j*rng.normal(size=(cp.d,64)))/np.sqrt(2*cp.d)
                rec=tpq_records(cb,cr@z,args.shots,rng)
            s=summarize(rec,2.8,min(300,args.bootstrap),args.seed+k)
            ci=np.array(s['ci95']);valid=np.isfinite(ci).all(axis=0)
            hits.append(valid&(np.array(ct)>=ci[0])&(np.array(ct)<=ci[1]));valids.append(valid);estimates.append(s['estimate'])
        coverage[method]=dict(replicates=args.replicates,coverage=np.mean(hits,axis=0).tolist(),
            resolved_fraction=np.mean(valids,axis=0).tolist(),rmse=np.sqrt(np.nanmean((np.array(estimates)-ct)**2,axis=0)).tolist(),
            note='Pilot coverage only; unresolved intervals count as failures. 1024 EPoQ pairs vs 64 TPQ vectors, not matched resources.')
    result=dict(config=vars(args),geometry=p.validate_geometry(),beta_initial=beta,gap=2.8,lambda_probe=.08,
        start=1.,duration=2.,observable='Wilson_2x2',rows=rows,euclidean=paths,coverage=coverage,
        oracle_normalization=float(1/rho.sum()),iid_matching_endpoints=int(np.sum(pairs[:,0]==pairs[:,1])),
        wall_seconds=time.perf_counter()-start,
        caveats=['Finite-window operational beta is not instantaneous equilibrium temperature.',
        'Dense effect matrices and exact iid boundary weights are validation oracles, not scalable algorithms.',
        'EPoQ path sampling is a real finite-Euclidean-step sampler; shot-noisy path campaigns remain to be run.',
        'Budgets differ; no end-to-end speedup claim. No finite-size extrapolation or hardware noise.'])
    path=ROOT/f'thermal_comparison_{args.size}x{args.size}'
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,list):return [clean(v) for v in x]
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    path.with_suffix('.json').write_text(json.dumps(clean(result),indent=2)+'\n')
    np.savez_compressed(str(path)+'_records.npz',**stored)
    plot(result,path)
    print('saved',path,'seconds',result['wall_seconds'],flush=True)


def plot(result,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for ax,metric in zip(axs,[2,3]):
        for j,row in enumerate(result['rows']):
            exact=np.array(row['refinement'])[:,metric]
            ax.plot(j,exact[0],'k_',ms=15,label='Exact ensemble, dt=.04' if j==0 else None)
            ax.fill_between([j-.38,j+.38],min(exact),max(exact),color='gray',alpha=.3,
                            label='dt refinement envelope (.04,.02,.01)' if j==0 else None)
            for offset,key,color in [(-.15,'EPoQ_iid_oracle_shot_measurement','tab:orange'),(.15,'TPQ_shot_measurement','tab:blue')]:
                s=row['estimators'][key];value=s['estimate'][metric];ci=np.array(s['ci95'])[:,metric]
                if np.isfinite(value) and np.isfinite(ci).all():
                    ax.vlines(j+offset,*ci,color=color)
                    ax.plot(j+offset,value,'o',color=color,label=key.replace('_shot_measurement','')+' 95% bootstrap' if j==0 else None)
                else:ax.text(j+offset, .95 if offset<0 else .85,'unresolved',rotation=90,transform=ax.get_xaxis_transform(),ha='center',va='top',color=color)
        ax.set_xticks(range(3),['static','matter H₀=.2','matter H₀=.8']);ax.grid(alpha=.2)
    axs[0].set_ylabel('Jointly measured Wilson loop');axs[1].set_ylabel('Finite-window inverse temperature β')
    axs[0].legend(fontsize=7)
    fig.suptitle(f'{result["config"]["size"]}×{result["config"]["size"]} Z₂: estimator comparison, unequal budgets\nStatistical intervals and numerical refinement shown separately')
    fig.savefig(path.with_suffix('.png'),dpi=180);fig.savefig(path.with_suffix('.pdf'));plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--size',type=int,default=3)
    ap.add_argument('--pairs',type=int,default=8192);ap.add_argument('--tpq',type=int,default=128)
    ap.add_argument('--shots',type=int,default=2000);ap.add_argument('--bootstrap',type=int,default=1000)
    ap.add_argument('--chains',type=int,default=32);ap.add_argument('--burn',type=int,default=2000)
    ap.add_argument('--draws',type=int,default=512);ap.add_argument('--thin',type=int,default=5)
    ap.add_argument('--replicates',type=int,default=100);ap.add_argument('--seed',type=int,default=20261026)
    run(ap.parse_args())
