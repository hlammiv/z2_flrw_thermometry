"""Coverage of the vector-resampling intervals at L = 3, where every target is known exactly (VALIDATION C).

Records: 1024 TPQ history vectors (history_tpq.py --size 3 --a-end 4 --hubble 0.1, stopped protocol) and 1024
sampled vectors of the sector-resolved adiabatic null (sector_adiabatic.py --size 3) per T0. They are split into
disjoint sets of n vectors (n = 8 and 16 for histories, as in the 5x5 sets; 32 for the null). For every set we form
the same ratio estimators as the 5x5 analysis and the same two kinds of interval:
  bootstrap: estimate +- z * (bootstrap standard deviation over vectors), z = 1 and 2;
  jackknife-t: estimate +- t_{n-1} * (jackknife standard error), at 68.3% and 95.4%;
and count how often the interval contains the exact value (exact_3x3_followups.py gapscan, Delta = 2.8, tau = 4,
lambda = 0.08). T_det and T_E are inverted on the exact Gibbs curves of H(4), so only the vector sampling is tested.
Quantities: beta_op, energy, T_det, T_E, T_det - T_E, radiation - matter of T_det - T_E (paired, same vectors) and
history - null of T_det - T_E (independent sets, errors added in quadrature as in the paper's single-set numbers).
At L = 3 the TPQ fluctuations are larger than at L = 5 (e^S is smaller), so this is a stringent test of the method,
not a direct calibration of the 5x5 intervals.

  python3 coverage_3x3.py --records ../results/lenore_followups_20261130/coverage_3x3 --out ../results/lenore_followups_20261130/coverage_3x3.json
"""
import argparse,glob,json,os
from pathlib import Path
import numpy as np
from scipy import stats

HIST=['dark_energy','matter','radiation'];GAP=2.8;LEVELS=[(.6827,1.),(.9545,2.)]


def load_hist(d):
    fs=sorted(glob.glob(f'{d}/batch_*.npz'));r=[np.load(f) for f in fs]
    return {k:np.concatenate([x[k] for x in r]) for k in r[0].files}


def curves(T0s):
    from exact_3x3_followups import Setup,GRID
    r=Setup().reader(4.);return GRID,r['curve']['beta_op'],r['curve']['energy']


def inv(x,xs,Ts):
    s=np.argsort(xs);return np.interp(x,xs[s],Ts[s],left=np.nan,right=np.nan)


def est(w,e,up,dn,cv):
    """Ratio estimators of one (re)sample: beta_op, energy, T_det, T_E, gap."""
    Ts,cb,ce=cv;b=np.log(dn/up)/GAP;E=e/w;Td=inv(b,cb,Ts);TE=inv(E,ce,Ts);return np.array([b,E,Td,TE,Td-TE])


def set_stats(rec,keys,idx,cv,B,rng,draws=None):
    """Central estimate, bootstrap sd and jackknife se of est() for one vector set; keys = (energy, stopped).
    draws: shared bootstrap resamples (positions within the set), so histories on the same vectors are paired."""
    ek,sk=keys
    def f(i):up,dn=rec[sk][i].sum(0);return est(rec['norm'][i].sum(),rec[ek][i].sum(),up,dn,cv)
    c=f(idx);n=len(idx);draws=draws if draws is not None else [rng.integers(0,n,n) for _ in range(B)]
    bs=np.array([f(idx[d]) for d in draws])
    jk=np.array([f(np.delete(idx,j)) for j in range(n)]);se=np.sqrt((n-1)/n*np.nansum((jk-jk.mean(0))**2,axis=0))
    return c,np.nanstd(bs,axis=0,ddof=1),se,bs,jk


def cover(c,sd,se,exact,n):
    out={}
    for p,z in LEVELS:
        t=stats.t.ppf(.5+p/2,n-1)
        out[f'bootstrap_{z:g}sigma']=np.abs(c-exact)<=z*sd
        out[f'jackknife_t_{p:.3f}']=np.abs(c-exact)<=t*se
    return out


def run(a):
    G=json.loads(Path(a.exact).read_text())['rows'];cv=curves(a.temperatures);rng=np.random.default_rng(a.seed)
    names=['beta_op','energy','T_det','T_E','T_det_minus_T_E'];res=dict(note=__doc__.split('\n\n')[0],names=names,rows=[])
    for T0 in a.temperatures:
        ex={r['history']:np.array([r['beta_op'],r['energy'],r['T_det'],r['T_E'],r['T_det']-r['T_E']]) for r in G
            if r['T0']==T0 and r['gap_energy']==GAP and r['tau']==4. and r['coupling']==.08}
        H=load_hist(f'{a.records}/hist_T{T0}');N=dict(np.load(f'{a.records}/null_T{T0}/adiabatic_records.npz'))
        nh,nn=len(H['norm']),len(N['norm']);row=dict(T0=T0,vectors=dict(history=nh,null=nn),full_sample={},sets={})
        # full-sample sanity check against the exact values
        for h in HIST+['null']:
            rec,keys=(N,('energy','stopped')) if h=='null' else (H,(f'{h}/energy',f'{h}/stopped'))
            idx=np.arange(len(rec['norm']));c,sd,_,_,_=set_stats(rec,keys,idx,cv,200,rng)
            row['full_sample'][h]=dict(estimate=c.tolist(),bootstrap_sd=sd.tolist(),exact=ex[h].tolist(),pull=((c-ex[h])/sd).tolist())
        nulls=[np.arange(k,k+a.null_n) for k in range(0,nn-a.null_n+1,a.null_n)]
        nstat=[set_stats(N,('energy','stopped'),i,cv,a.bootstrap,rng) for i in nulls]
        for n in a.n:
            sets=[np.arange(k,k+n) for k in range(0,nh-n+1,n)];acc={};nan=0
            for k,idx in enumerate(sets):
                dr=[rng.integers(0,n,n) for _ in range(a.bootstrap)]   # one bootstrap over vectors for every history
                S={h:set_stats(H,(f'{h}/energy',f'{h}/stopped'),idx,cv,a.bootstrap,rng,dr) for h in HIST}
                for h in HIST:
                    c,sd,se,_,_=S[h]
                    for q,v in cover(c,sd,se,ex[h],n).items():acc.setdefault(f'{h}/{q}',[]).append(v)
                    nc,nsd,nse,_,_=nstat[k%len(nstat)]   # history - null, independent sets, quadrature errors
                    d=c[4]-nc[4];dsd=np.hypot(sd[4],nsd[4]);dse=np.hypot(se[4],nse[4]);dex=ex[h][4]-ex['null'][4]
                    for q,v in cover(np.array([d]),np.array([dsd]),np.array([dse]),np.array([dex]),n).items():acc.setdefault(f'{h}_minus_null_gap/{q}',[]).append(v)
                    nan+=int(np.any(~np.isfinite(c)))
                # radiation - matter on the same vectors: paired bootstrap and jackknife
                (cr,_,_,br,jr),(cm,_,_,bm,jm)=S['radiation'],S['matter']
                d=cr[4]-cm[4];dsd=np.nanstd(br[:,4]-bm[:,4],ddof=1);jd=jr[:,4]-jm[:,4];dse=np.sqrt((n-1)/n*np.nansum((jd-jd.mean())**2))
                for q,v in cover(np.array([d]),np.array([dsd]),np.array([dse]),np.array([ex['radiation'][4]-ex['matter'][4]]),n).items():
                    acc.setdefault(f'radiation_minus_matter_gap/{q}',[]).append(v)
            summ={}
            for key,v in acc.items():
                v=np.array(v);m=v.mean(0);summ[key]=dict(coverage=m.tolist(),binomial_se=np.sqrt(m*(1-m)/len(v)).tolist(),sets=len(v))
            row['sets'][str(n)]=dict(sets=len(sets),null_sets=len(nulls),null_n=a.null_n,non_finite_set_estimates=nan,coverage=summ)
        res['rows'].append(row)
    return res


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--records',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--exact',default=str(Path(__file__).resolve().parent.parent/'results/exact_3x3_followups/gapscan.json'))
    ap.add_argument('--temperatures',type=float,nargs='+',default=[1.8,1.4,1.1]);ap.add_argument('--n',type=int,nargs='+',default=[8,16])
    ap.add_argument('--null-n',type=int,default=32);ap.add_argument('--bootstrap',type=int,default=1000);ap.add_argument('--seed',type=int,default=5)
    a=ap.parse_args();res=run(a);Path(a.out).write_text(json.dumps(res,indent=1));print('saved',a.out)
    for r in res['rows']:
        print(f"T0={r['T0']} full-sample pulls (beta, E, Tdet, TE, gap):")
        for h,x in r['full_sample'].items():print(f"   {h:11s} "+' '.join(f'{p:+.2f}' for p in x['pull']))
        for n,s in r['sets'].items():
            print(f"  n={n}: {s['sets']} sets, non-finite {s['non_finite_set_estimates']}")
            for k,v in s['coverage'].items():print(f"    {k:45s} "+' '.join(f'{c:.2f}' for c in v['coverage']))


if __name__=='__main__':
    main()
