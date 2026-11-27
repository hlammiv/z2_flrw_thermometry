"""Compare 4x4 history states with the static Gibbs reference on H(a_end).

For each history (stopped detector protocol, which matches the Gibbs reference's
detector exactly) it infers three Gibbs temperatures, from beta_op, from P_up
alone and from P_down alone, and the residual of every recorded observable from
Gibbs at the beta_op temperature. If one Gibbs state described the history, the
three temperatures would agree and the residuals would vanish.

Errors: independent bootstraps over history vectors and Gibbs vectors (different
random vectors), each replicate interpolated linearly in T on the grid.

Run from research/:
  python3 history_vs_gibbs.py HISTORY_RUN_DIR GIBBS_RUN_DIR... --out FILE.json
"""
import argparse,json
from pathlib import Path
import numpy as np
import history_tpq,gibbs_reference_tpq
from large_thermal import clean


def load_many(load,dirs):
    recs=[load(d) for d in dirs];return {k:np.concatenate([r[k] for r in recs]) for k in recs[0]}


def invert(curve,temps,value):
    """Temperature where a monotone curve on the grid equals value (nan outside the grid)."""
    c=np.asarray(curve);order=np.argsort(c)
    if value<c.min() or value>c.max():return np.nan
    return float(np.interp(value,c[order],np.asarray(temps)[order]))


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('history',nargs='+',help='history_tpq run dirs, then --gibbs dirs')
    ap.add_argument('--gibbs',nargs='+',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--bootstrap',type=int,default=1000);ap.add_argument('--seed',type=int,default=7)
    a=ap.parse_args()
    hcfg=json.loads((Path(a.history[0])/'config.json').read_text())['config']
    gcfg=json.loads((Path(a.gibbs[0])/'config.json').read_text())['config']
    for k in ['size','je','jb','a_end','tau','gap','coupling','probe','dt']:
        if hcfg[k]!=gcfg[k]:raise SystemExit(f'history and Gibbs runs differ in {k}')
    H=load_many(history_tpq.load,a.history);G=load_many(gibbs_reference_tpq.load,a.gibbs)
    hargs=argparse.Namespace(**hcfg);temps=gcfg['temperatures'];lam2=gcfg['coupling']**2;gap=gcfg['gap']
    p=gibbs_reference_tpq.frozen(argparse.Namespace(**gcfg))
    obs_names=[o[0] for o in history_tpq.observables(p)]
    names=[s[0] for s in history_tpq.schedule(hargs)]
    rng=np.random.default_rng(a.seed);nh=len(H['norm']);ng=len(G[f'T{temps[0]:g}/norm'])
    reps=[(np.arange(nh),np.arange(ng))]+[(rng.integers(0,nh,nh),rng.integers(0,ng,ng)) for _ in range(a.bootstrap)]
    rows=[]
    for ih,ig in reps:
        gib={}
        for T in temps:
            k=f'T{T:g}';w=G[k+'/norm'][ig].sum();up,down=G[k+'/stopped'][ig].sum(0)/w/lam2
            gib[T]=dict(up=up,down=down,beta=np.log(down/up)/gap,obs=G[k+'/obs'][ig].sum(0)/w,energy=G[k+'/energy'][ig].sum()/w)
        row={}
        for h in names:
            w=H['norm'][ih].sum();up,down=H[f'{h}/stopped'][ih].sum(0)/w/lam2;beta=np.log(down/up)/gap
            o=H[f'{h}/obs'][ih].sum(0)/w
            tb=invert([gib[T]['beta'] for T in temps],temps,beta)
            tu=invert([gib[T]['up'] for T in temps],temps,up);td=invert([gib[T]['down'] for T in temps],temps,down)
            pred=np.array([np.interp(tb,temps,[gib[T]['obs'][j] for T in temps]) for j in range(len(obs_names))]) if np.isfinite(tb) else np.full(len(obs_names),np.nan)
            te=invert([gib[T]['energy'] for T in temps],temps,H[f'{h}/energy'][ih].sum()/w) if f'{h}/energy' in H else np.nan
            row[h]=dict(T_energy=te,T_beta=tb,T_up=tu,T_down=td,dT=td-tu,obs=o,pred=pred,resid=o-pred,
                        energy_at_T_beta=np.interp(tb,temps,[gib[T]['energy'] for T in temps]) if np.isfinite(tb) else np.nan)
        rows.append(row)
    def s(get):
        v=np.array([get(r) for r in rows],dtype=float);b=v[1:]
        return dict(estimate=np.asarray(v[0]).tolist(),standard_error=np.nanstd(b,0,ddof=1).tolist(),
                    unresolved_fraction=np.mean(~np.isfinite(b),0).tolist())
    res={h:dict(T_energy=s(lambda r:r[h]['T_energy']),T_beta=s(lambda r:r[h]['T_beta']),T_up=s(lambda r:r[h]['T_up']),T_down=s(lambda r:r[h]['T_down']),
                T_down_minus_T_up=s(lambda r:r[h]['dT']),gibbs_energy_at_T_beta=s(lambda r:r[h]['energy_at_T_beta']),
                observables=dict(names=obs_names,history=s(lambda r:r[h]['obs']),gibbs_at_T_beta=s(lambda r:r[h]['pred']),
                                 residual=s(lambda r:r[h]['resid']))) for h in names}
    out=dict(history_runs=a.history,gibbs_runs=a.gibbs,history_vectors=nh,gibbs_vectors=ng,temperatures=temps,results=res,
             caveats=['Gibbs reference is the frozen H(a_end), not the adiabatic null.',
                      'Detector temperatures use the stopped protocol only.',
                      'T_energy is nan when the history run did not record energy (runs before 2026-11-19 13:40).',
                      'Linear interpolation on the T grid; bootstrap errors, coverage not validated.',
                      'Residual z-scores are pointwise; many observables, no multiplicity correction.'])
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(clean(out),indent=1))
    print('saved',a.out)


if __name__=='__main__':
    main()
