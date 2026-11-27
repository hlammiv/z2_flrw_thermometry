"""Detector calibration: map the raw stopped-protocol ratio beta_op to a detector temperature.

The stopped protocol runs the detector window on the frozen H(a_end). The static Gibbs reference
(`gibbs_reference_tpq.py` / `gibbs_reference_gpu.py`) records the same detector call on Gibbs states
of that H(a_end) at a grid of temperatures. That gives the calibration curve beta_op^G(T). A measured
beta_op is converted to T_det by inverting this curve (linear interpolation in T, no extrapolation).

A thermal state should give T_det = T_E, its energy-matched temperature (taken from the Gibbs E(T)
curve). The null is close to thermal at its energy, so T_det(null) - T_E(null) tests the thermometer.
For the histories, T_det - T_E measures how far the detector reading departs from the energy-matched
temperature.

Errors: bootstrap over vectors, independently for the Gibbs curve and for each target set; the histories
share their vectors, so history contrasts are paired. TPQ noise per vector is of order exp(-S/2), and a
bootstrap over few vectors underestimates it.

Only valid for the stopped protocol at the a_end, J_E, J_B, tau, gap, coupling and probe of the Gibbs
reference (the script checks the configs). The during protocol has no static calibration.

  python3 detector_calibration.py --gibbs RUN/gibbs/s_* --hist RUN/hist/s_* --null RUN/null --out cal.json
"""
import argparse,json,sys
from pathlib import Path
import numpy as np

HIST=['dark_energy','matter','radiation']
CHECK=['je','jb','a_end','tau','gap','coupling','probe','dt']


def batches(d):return sorted(Path(d).glob('batch_????.npz'))


def load(dirs):
    recs=[{k:np.concatenate([np.load(f)[k] for f in batches(d)]) for k in np.load(batches(d)[0]).files} for d in dirs if batches(d)]
    return {k:np.concatenate([r[k] for r in recs]) for k in recs[0]} if recs else None


def config(d):
    p=Path(d,'config.json')
    if not p.exists():p=next(Path(d).glob('*/config.json'),None) or next(Path(d).glob('manifest*.json'),None)
    if p is None:return {}
    c=json.loads(p.read_text());return c.get('config',c)


def check_configs(ref,others):
    bad=[]
    for lab,c in others:
        for k in CHECK:
            if k not in ref or k not in c:continue
            same=ref[k]==c[k] if isinstance(ref[k],str) else np.isclose(float(ref[k]),float(c[k]))
            if not same:bad.append(f'{lab}: {k} = {c[k]} (Gibbs reference {ref[k]})')
    return bad


def gibbs_curves(rec,i,gap):
    Ts=sorted({float(k.split('/')[0][1:]) for k in rec});E=[];B=[]
    for T in Ts:
        k=f'T{T:g}';w=rec[f'{k}/norm'][i].sum();E.append(rec[f'{k}/energy'][i].sum()/w)
        up,dn=rec[f'{k}/stopped'][i].sum(0)/w;B.append(np.log(dn/up)/gap)
    return np.array(Ts),np.array(E),np.array(B)


def hybrid_curves(path,rng,reps):
    """Hybrid low-level Gibbs curve (gibbs_lowlevel.py combine): central values plus `reps` Gaussian replicates
    from its quoted standard errors (independent per T; those errors come from a bootstrap over few rest vectors)."""
    h=json.loads(Path(path).read_text());rows=sorted(h['rows'],key=lambda r:r['T'])
    T=np.array([r['T'] for r in rows]);E,Es=np.array([r['energy'] for r in rows]).T;B,Bs=np.array([r['beta_op'] for r in rows]).T
    return T,[(E,B)]+[(E+Es*rng.normal(size=len(T)),B+Bs*rng.normal(size=len(T))) for _ in range(reps)]


def splice(tpq,hyb):
    """Hybrid points for T <= max hybrid T, TPQ grid above it."""
    (Tg,Eg,Bg),(Th,(Eh,Bh))=tpq,hyb;k=Tg>Th.max()+1e-9
    return np.r_[Th,Tg[k]],np.r_[Eh,Eg[k]],np.r_[Bh,Bg[k]]


def invert(x,xs,Ts):
    """T at which the curve xs(Ts) equals x; nan outside the grid or if the curve is not monotone."""
    d=np.diff(xs)
    if not (np.all(d>0) or np.all(d<0)):return np.nan
    s=np.argsort(xs);return float(np.interp(x,xs[s],Ts[s],left=np.nan,right=np.nan))


def target_sets(a):
    out=[]
    if a.null:
        dirs=sorted(Path(a.null).glob('samples_s*'))
        if dirs:out.append(('null',load(dirs),lambda r,i,lab:(r['norm'][i].sum(),r['energy'][i].sum(),r['stopped'][i].sum(0)),dirs))
    for lab,ds in [('hist',a.hist),('hist2',a.hist2)]:
        if ds:out.append((lab,load(ds),None,ds))
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--gibbs',nargs='+',required=True);ap.add_argument('--hist',nargs='*');ap.add_argument('--hist2',nargs='*',help='second history set, e.g. H = 0.05')
    ap.add_argument('--null');ap.add_argument('--out',required=True);ap.add_argument('--bootstrap',type=int,default=1000);ap.add_argument('--seed',type=int,default=11)
    ap.add_argument('--hybrid',help='hybrid_gibbs.json (gibbs_lowlevel.py); replaces the TPQ curve at T <= its largest T')
    a=ap.parse_args()
    G=load(a.gibbs);gcfg=config(a.gibbs[0]);gap=float(gcfg.get('gap',2.8))
    n=len(next(v for k,v in G.items() if k.endswith('/norm')));rng=np.random.default_rng(a.seed)
    greps=[np.arange(n)]+[rng.integers(0,n,n) for _ in range(a.bootstrap)]
    gc=[gibbs_curves(G,i,gap) for i in greps]
    if a.hybrid:
        cf=next(Path(a.hybrid).parent.glob('rest_s*_config.json'),None);hcfg=json.loads(cf.read_text()) if cf else {}
        hcfg=dict(hcfg,a_end=hcfg.get('a'))
        Th,hr=hybrid_curves(a.hybrid,rng,a.bootstrap);gc=[splice(c,(Th,h)) for c,h in zip(gc,hr)]
    Ts=gc[0][0]
    res=dict(gibbs=dict(dirs=a.gibbs,vectors=n,config=gcfg,temperatures=Ts.tolist(),
        energy=gc[0][1].tolist(),beta_op=gc[0][2].tolist(),beta_op_se=np.std([c[2] for c in gc[1:]],0,ddof=1).tolist(),
        beta_op_monotone_fraction=float(np.mean([np.all(np.diff(c[2])>0) or np.all(np.diff(c[2])<0) for c in gc]))))
    warn=check_configs(gcfg,[('hybrid',hcfg)]) if a.hybrid else []
    if a.hybrid:res['gibbs']['hybrid']=dict(file=a.hybrid,temperatures=Th.tolist())
    print(f'Gibbs calibration ({n} vectors, gap {gap}):');print('   T     E        beta_op^G      1/T')
    for j,T in enumerate(Ts):print(f'  {T:4.2f} {res["gibbs"]["energy"][j]:8.3f}  {res["gibbs"]["beta_op"][j]:.4f}({res["gibbs"]["beta_op_se"][j]:.4f})  {1/T:.4f}')
    for lab,rec,fn,dirs in target_sets(a):
        warn+=check_configs(gcfg,[(lab,config(dirs[0]))])
        m=len(rec['norm']);reps=[np.arange(m)]+[rng.integers(0,m,m) for _ in range(a.bootstrap)]
        names=['state'] if lab=='null' else HIST
        def stats(i,g,name):
            if lab=='null':w,e,(up,dn)=fn(rec,i,name)
            else:
                w=rec['norm'][i].sum();up,dn=rec[f'{name}/stopped'][i].sum(0)
                e=rec[f'{name}/energy'][i].sum() if f'{name}/energy' in rec else np.nan   # older records lack energy: T_E = nan
            e/=w;b=np.log(dn/up)/gap;Tg,Eg,Bg=g
            s=np.argsort(Eg);TE=float(np.interp(e,Eg[s],Tg[s],left=np.nan,right=np.nan))
            return np.array([e,b,invert(b,Bg,Tg),TE])
        # bootstrap the targets and the Gibbs curve together (independent resamples)
        vals={nm:np.array([stats(reps[k],gc[k if k<len(gc) else 0],nm) for k in range(len(reps))]) for nm in names}
        out={}
        for nm,v in vals.items():
            d=np.c_[v,v[:,2]-v[:,3]];m0=d[0]
            with np.errstate(all='ignore'):
                import warnings;warnings.simplefilter('ignore');se=np.nanstd(d[1:],0,ddof=1);bad=np.mean(~np.isfinite(d[1:,2]))
            out[nm]=dict(zip(['energy','beta_op','T_det','T_E','T_det_minus_T_E'],[[float(x),float(y)] for x,y in zip(m0,se)]),fraction_outside_grid=float(bad))
        if lab!='null':
            for x,y in [('matter','dark_energy'),('radiation','dark_energy'),('radiation','matter')]:
                d=vals[x][:,2]-vals[y][:,2]
                with np.errstate(all='ignore'):out[f'{x}-{y}']=dict(T_det=[float(d[0]),float(np.nanstd(d[1:],ddof=1))])
        res[lab]=dict(dirs=[str(x) for x in dirs],vectors=m,results=out)
        print(f'\n{lab} ({m} vectors):  T_det = detector temperature, T_E = energy-matched temperature')
        for nm,r in out.items():
            if 'beta_op' in r:print(f'  {nm:12s} beta_op {r["beta_op"][0]:.4f}({r["beta_op"][1]:.4f})  T_det {r["T_det"][0]:.3f}({r["T_det"][1]:.3f})  '
                                     f'T_E {r["T_E"][0]:.3f}({r["T_E"][1]:.3f})  T_det-T_E {r["T_det_minus_T_E"][0]:+.3f}({r["T_det_minus_T_E"][1]:.3f})'
                                     +(f'  [{100*r["fraction_outside_grid"]:.0f}% of resamples outside the T grid]' if r['fraction_outside_grid']>0 else ''))
            else:print(f'  {nm:24s} T_det {r["T_det"][0]:+.3f}({r["T_det"][1]:.3f})')
    if warn:print('\nCONFIG MISMATCH (calibration not valid for these):\n  '+'\n  '.join(warn))
    res['config_mismatch']=warn
    res['caveats']=['Stopped protocol only; the during protocol has no static calibration.',
                    'Linear interpolation on the Gibbs T grid; values outside it are nan (no extrapolation).',
                    'TPQ noise per vector ~exp(-S/2); bootstrap over few vectors underestimates it.']
    if a.hybrid:res['caveats'].append('Hybrid curve errors are Gaussian replicates from an 8-rest-vector bootstrap; they may be underestimated.')
    Path(a.out).write_text(json.dumps(res,indent=1));print('\nsaved',a.out)
    return 1 if warn else 0


if __name__=='__main__':
    sys.exit(main())
