"""4x4 histories vs the symmetry-resolved adiabatic null, dt check, and 3x3 vs 4x4 null offset.

Inputs (defaults are the 2026-11-19/20 runs):
  history runs at dt 0.04 (local) and dt 0.02 (Lenore), same seeds -> paired vectors;
  Gibbs reference on H(a=2); sector_adiabatic 4x4 output.
Writes one JSON. Run from research/:
  OPENBLAS_NUM_THREADS=1 python3 null_comparison_4x4.py --out ../results/local_20261120/null_comparison_4x4.json
"""
import argparse,json
from pathlib import Path
import numpy as np
import history_tpq,gibbs_reference_tpq
from history_vs_gibbs import load_many,invert
from large_thermal import clean

R=Path(__file__).resolve().parent.parent/'results'


def ratio(rec,key,i,lam2=None,norm='norm'):
    w=rec[norm][i].sum();x=rec[key][i].sum(0)/w
    return x/lam2 if lam2 else x


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--coarse',nargs='+',default=[str(R/f'local_20261119/history_tpq_4x4/s0{i}') for i in range(4)])
    ap.add_argument('--fine',nargs='+',default=[str(R/f'lenore_20261117/history_tpq_4x4_dt002/s0{i}') for i in range(4)])
    ap.add_argument('--gibbs',nargs='+',default=[str(R/f'local_20261119/gibbs_reference_4x4/s0{i}') for i in range(4)])
    ap.add_argument('--null',default=str(R/'lenore_20261117/sector_adiabatic_4x4'))
    ap.add_argument('--bootstrap',type=int,default=1000);ap.add_argument('--out',required=True)
    a=ap.parse_args()
    C=load_many(history_tpq.load,a.coarse);F=load_many(history_tpq.load,a.fine);G=load_many(gibbs_reference_tpq.load,a.gibbs)
    if not np.allclose(C['norm'],F['norm'],rtol=1e-12):raise SystemExit('dt runs are not paired (different vectors)')
    cfg=json.loads((Path(a.fine[0])/'config.json').read_text())['config'];gcfg=json.loads((Path(a.gibbs[0])/'config.json').read_text())['config']
    null=json.loads((Path(a.null)/'sector_adiabatic.json').read_text());nrec=dict(np.load(Path(a.null)/'adiabatic_records.npz'))
    lam2=cfg['coupling']**2;gap=cfg['gap'];temps=gcfg['temperatures']
    names=[s[0] for s in history_tpq.schedule(argparse.Namespace(**cfg))]
    obs_names=null['exact']['names'];null_obs=np.array(null['exact']['estimate']);null_e=null['exact']['energy']
    rng=np.random.default_rng(11);nh=len(C['norm']);ng=len(G[f'T{temps[0]:g}/norm']);nn=len(nrec['norm'])
    reps=[(np.arange(nh),np.arange(ng),np.arange(nn))]+[(rng.integers(0,nh,nh),rng.integers(0,ng,ng),rng.integers(0,nn,nn)) for _ in range(a.bootstrap)]
    rows=[]
    for ih,ig,inn in reps:
        gib={T:dict(e=G[f'T{T:g}/energy'][ig].sum()/G[f'T{T:g}/norm'][ig].sum(),obs=ratio(G,f'T{T:g}/obs',ig,norm=f'T{T:g}/norm')) for T in temps}
        def gibbs_at_energy(e):
            t=invert([gib[T]['e'] for T in temps],temps,e)
            return t,(np.array([np.interp(t,temps,[gib[T]['obs'][j] for T in temps]) for j in range(len(obs_names))]) if np.isfinite(t) else np.full(len(obs_names),np.nan))
        w=nrec['norm'][inn].sum();nup,ndown=nrec['stopped'][inn].sum(0)/w/lam2
        tn,gn=gibbs_at_energy(null_e)
        row=dict(null=dict(T_energy=tn,gibbs_obs=gn,offset=null_obs-gn,up=nup,down=ndown,beta=np.log(ndown/nup)/gap))
        for h in names:
            oc=ratio(C,f'{h}/obs',ih);of=ratio(F,f'{h}/obs',ih)
            dc=ratio(C,f'{h}/stopped',ih,lam2);df=ratio(F,f'{h}/stopped',ih,lam2)
            dd=ratio(C,f'{h}/during',ih,lam2);ddf=ratio(F,f'{h}/during',ih,lam2)
            ef=F[f'{h}/energy'][ih].sum()/F['norm'][ih].sum();te,ge=gibbs_at_energy(ef)
            row[h]=dict(dt_obs=of-oc,dt_stopped=df/dc-1,dt_during=ddf/dd-1,energy=ef,T_energy=te,
                        minus_null_obs=of-null_obs,minus_gibbsE_obs=of-ge,
                        stopped_vs_null=np.log(df/np.array([nup,ndown])))
        rows.append(row)
    def s(get):
        v=np.array([get(r) for r in rows],dtype=float);return dict(estimate=v[0].tolist(),standard_error=np.nanstd(v[1:],0,ddof=1).tolist())
    res=dict(null=dict(T_energy=s(lambda r:r['null']['T_energy']),energy=null_e,
                       observables=dict(names=obs_names,null_exact=null_obs.tolist(),gibbs_at_null_energy=s(lambda r:r['null']['gibbs_obs']),
                                        offset=s(lambda r:r['null']['offset'])),
                       detector=dict(P_up=s(lambda r:r['null']['up']),P_down=s(lambda r:r['null']['down']),beta=s(lambda r:r['null']['beta']))))
    for h in names:
        res[h]={k:s(lambda r,k=k:r[h][k]) for k in rows[0][h]}
    out=dict(inputs=vars(a),vectors=dict(history=nh,gibbs=ng,null=nn),observable_names=obs_names,results=res,
             caveats=['dt shifts are paired (same TPQ vectors at dt 0.04 and 0.02).',
                      'History-minus-null errors include history noise only; the null observables are exact.',
                      'Null detector values are sampled (128 vectors); Gibbs curves interpolated linearly in T.'])
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(clean(out),indent=1));print('saved',a.out)


if __name__=='__main__':
    main()
