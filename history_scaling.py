"""Histories minus the adiabatic null at the largest size, and the size table 4x4 -> 5x5.

Reads raw records, so errors are bootstraps:
  --hist   history_tpq run dirs (any size; same config); dirs without a finished
           batch are skipped and reported;
  --null   function_null_pipeline model dir holding samples_s*/batch_*.npz (sampled
           observables, energy and, when sampled with --detector, the stopped detector);
  --halves two model dirs built from disjoint probe halves (optional): half their
           difference is reported as the model (probe-noise) error, separately from
           the sampling error;
  --l4     null_comparison_4x4.json (exact 4x4 null) for the size table.
History and null vectors are resampled independently.
Run from research/ (light: seconds):
  python3 history_scaling.py --hist RUNS/hist/s_* --null RUNS/null --out ../results/.../history_scaling_5x5.json
"""
import argparse,json
from pathlib import Path
import numpy as np

R=Path(__file__).resolve().parent.parent/'results'
KEY=['plaquette','electric','Wilson_2x2','Y_center','Wilson_2x2_centred','Wilson_3x3','plaquette_0_0']


def load_hist(dirs):
    recs,cfg,used,skipped=[],None,[],[]
    for d in dirs:
        files=sorted(Path(d).glob('batch_????.npz'))
        if not files:skipped.append(str(d));continue
        c=json.loads((Path(d)/'config.json').read_text())['config']
        c0={k:v for k,v in c.items() if k not in ('seed','tpq')}
        if cfg is None:cfg=c0
        elif c0!=cfg:raise SystemExit(f'{d}: config differs from the first run')
        recs.append({k:np.concatenate([np.load(f)[k] for f in files]) for k in np.load(files[0]).files});used.append(str(d))
    if not recs:return None,cfg,used,skipped
    return {k:np.concatenate([r[k] for r in recs]) for k in recs[0]},cfg,used,skipped


def load_null(d):
    files=sorted(Path(d).glob('samples_s*/batch_*.npz'))
    if not files:return None,None
    zs=[np.load(f) for f in files];names=[str(x) for x in zs[0]['names']]
    return {k:np.concatenate([z[k] for z in zs]) for k in zs[0].files if k!='names'},names


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--hist',nargs='+',required=True);ap.add_argument('--null',required=True)
    ap.add_argument('--halves',nargs=2,default=None)
    ap.add_argument('--l4',default=str(R/'local_20261120/null_comparison_4x4.json'))
    ap.add_argument('--bootstrap',type=int,default=1000);ap.add_argument('--out',required=True)
    a=ap.parse_args()
    H,cfg,used,skipped=load_hist(a.hist);N,nnames=load_null(a.null)
    if H is None or N is None:raise SystemExit(f'nothing to analyse yet: history batches in {used or "none"}, null samples {"found" if N is not None else "none"}')
    from history_tpq import schedule
    names_h=[s[0] for s in schedule(argparse.Namespace(**cfg))];lam2=cfg['coupling']**2
    from square_probe import Patch
    if cfg['size']<5:
        from history_tpq import observables;obs_names=[o[0] for o in observables(Patch(cfg['size'],cfg['size'],je=cfg['je'],jb=cfg['jb']))]
    else:obs_names=nnames
    if obs_names!=nnames:raise SystemExit('history and null observable lists differ')
    nh,nn=len(H['norm']),len(N['norm']);rng=np.random.default_rng(17)
    reps=[(np.arange(nh),np.arange(nn))]+[(rng.integers(0,nh,nh),rng.integers(0,nn,nn)) for _ in range(a.bootstrap)]
    has_det='stopped' in N
    rows=[]
    for ih,inn in reps:
        wn=N['norm'][inn].sum();nobs=N['obs'][inn].sum(0)/wn;row=dict(null_obs=nobs,null_energy=N['energy'][inn].sum()/wn)
        if has_det:row['null_det']=N['stopped'][inn].sum(0)/wn/lam2
        for h in names_h:
            w=H['norm'][ih].sum();o=H[f'{h}/obs'][ih].sum(0)/w
            row[h]=dict(minus_null=o-nobs,energy=(H[f'{h}/energy'][ih].sum()/w if f'{h}/energy' in H else np.nan))
            d=H[f'{h}/stopped'][ih].sum(0)/w/lam2;row[h]['stopped']=d
            if has_det:row[h]['log_stopped_vs_null']=np.log(d/row['null_det'])
        rows.append(row)
    def stat(get):
        v=np.array([np.atleast_1d(get(r)) for r in rows],dtype=float);return dict(estimate=v[0].tolist(),standard_error=np.std(v[1:],0,ddof=1).tolist())
    res=dict(null=dict(observables=stat(lambda r:r['null_obs']),energy=stat(lambda r:r['null_energy'])))
    if has_det:res['null']['detector_per_coupling2']=stat(lambda r:r['null_det'])
    for h in names_h:
        res[h]={k:stat(lambda r,k=k:r[h][k]) for k in rows[0][h]}
        m=np.array(res[h]['minus_null']['estimate']);e=np.array(res[h]['minus_null']['standard_error'])
        res[h]['beyond_3sigma']=int(np.sum(abs(m)>3*e))
    model_error=None
    if a.halves:
        hv=[load_null(d)[0] for d in a.halves]
        if all(x is not None for x in hv):
            est=[x['obs'].sum(0)/x['norm'].sum() for x in hv];model_error=(abs(est[0]-est[1])/2).tolist()
    # size table on shared observable names
    size=dict()
    if a.l4 and Path(a.l4).exists():
        l4=json.loads(Path(a.l4).read_text());n4=l4['observable_names']
        for h in names_h:
            if h not in l4['results']:continue
            size[h]={}
            for k in KEY:
                if k not in n4 or k not in obs_names:continue
                i4,i5=n4.index(k),obs_names.index(k)
                r4=l4['results'][h]['minus_null_obs'];r5=res[h]['minus_null']
                size[h][k]={'4x4':[r4['estimate'][i4],r4['standard_error'][i4]],f'{cfg["size"]}x{cfg["size"]}':[r5['estimate'][i5],r5['standard_error'][i5]]}
    out=dict(inputs=vars(a),history_runs_used=used,history_runs_skipped=skipped,config=cfg,
             vectors=dict(history=nh,null=nn),observable_names=obs_names,results=res,model_error=model_error,size_table=size,
             caveats=['Null observables are sampled from the function-based null (not exact) beyond 4x4.',
                      'Model (probe-noise) error is separate from the sampling errors; '+('given in model_error.' if model_error else 'not measured in this run (4x4: ~0.0013 rms per 16-probe model).'),
                      'History and null vectors are independent, so errors add in quadrature (no pairing).'])
    from large_thermal import clean
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(clean(out),indent=1))
    ix=[obs_names.index(k) for k in KEY if k in obs_names]
    print(f'{cfg["size"]}x{cfg["size"]}: {nh} history vectors from {len(used)} runs ({len(skipped)} without batches), {nn} null vectors')
    print(f'{"history":12s}'+''.join(f'{obs_names[i][:14]:>18s}' for i in ix)+'   >3sig'+('   lnPup/null  lnPdown/null' if has_det else ''))
    for h in names_h:
        m=res[h]['minus_null']
        line=f'{h:12s}'+''.join(f'  {m["estimate"][i]:+.4f}({m["standard_error"][i]:.4f})' for i in ix)+f'   {res[h]["beyond_3sigma"]:2d}/{len(obs_names)}'
        if has_det:l=res[h]['log_stopped_vs_null'];line+=f'   {l["estimate"][0]:+.3f}({l["standard_error"][0]:.3f})  {l["estimate"][1]:+.3f}({l["standard_error"][1]:.3f})'
        print(line)
    for h,t in size.items():
        print(h,' '.join(f'{k}: '+' -> '.join(f'{v[0]:+.4f}({v[1]:.4f})' for v in t[k].values()) for k in t))
    print('saved',a.out)


if __name__=='__main__':
    main()
