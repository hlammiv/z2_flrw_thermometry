"""Temperature along the expansion at L = 5 (referee A1): T_det and T_E of the a_end = 4, H(a_end) = 0.1 histories at
T0 = 1.8, read with the stopped protocol at a = 1.5, 2, 3 (GPU runs of 2026-11-30) and at a = 4 (production runs).

The intermediate runs use the same 8 seeds and the same h0 = 0.1 * 4^q as the a = 4 runs (history_gpu.py --a-end a
--hubble 0.1 (4/a)^q --histories h), so every history at every a starts from the same TPQ vector: contrasts between
histories and between scale factors are paired. One bootstrap over the 8 vectors is shared by all histories and all a;
each Gibbs curve is resampled independently (TPQ at a = 1.5, 2, 3; at a = 4 the hybrid/TPQ curve of
detector_calibration.py). The adiabatic null exists at a = 2 (function-based, 16 vectors) and a = 4 (32 vectors) only.

  python3 trajectory_5x5.py --out ../results/lenore_followups_20261130/trajectory_5x5_T1.8.json
"""
import argparse,json
from pathlib import Path
import numpy as np
from detector_calibration import load,gibbs_curves,hybrid_curves,splice,invert,HIST

ROOT=Path(__file__).resolve().parent.parent;FU=ROOT/'results/lenore_followups_20261130';C5=ROOT/'results/lenore_20261117/campaign_5x5_overnight'
REC=C5/'records';SEEDS=[20261119+10*i for i in range(8)];GAP=2.8;Q={'dark_energy':0.,'matter':1.5,'radiation':2.}
GIBBS={1.5:[FU/'gibbs_5x5_a1.5/s_431',FU/'gibbs_5x5_a1.5/s_432'],2.:[REC/'gibbs/s_401',REC/'gibbs/s_402'],3.:[FU/'gibbs_5x5_a3/s_441',FU/'gibbs_5x5_a3/s_442']}
GIBBS_EXT={2.:[FU/'gibbs_5x5_a2/s_401',FU/'gibbs_5x5_a2/s_402']}   # same seeds, T = 1.8-2.4
NULL={2.:sorted((REC/'null').glob('samples_s3*')),4.:sorted((REC/'campaign_5x5_coldlong_20261122/aend4_T1.8/null').glob('samples_s*'))}


def tpq_curve(a,i):
    G=load(GIBBS[a]);T,E,B=gibbs_curves(G,i,GAP)
    ext=[d for d in GIBBS_EXT.get(a,[]) if (d/'gibbs_reference.json').exists()]
    if len(ext)==len(GIBBS_EXT.get(a,[1])) and ext:
        X=load(ext);T2,E2,B2=gibbs_curves(X,i,GAP);T,E,B=np.r_[T,T2],np.r_[E,E2],np.r_[B,B2];o=np.argsort(T);T,E,B=T[o],E[o],B[o]
    return T,E,B


def reading(w,e,up,dn,g):
    T,E,B=g;b=np.log(dn/up)/GAP;s=np.argsort(E);TE=float(np.interp(e/w,E[s],T[s],left=np.nan,right=np.nan));Td=invert(b,B,T)
    return np.array([b,e/w,Td,TE,Td-TE])


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--out',required=True)
    ap.add_argument('--bootstrap',type=int,default=1000);ap.add_argument('--seed',type=int,default=23);a=ap.parse_args()
    rng=np.random.default_rng(a.seed);B=a.bootstrap;n=len(SEEDS);vreps=[np.arange(n)]+[rng.integers(0,n,n) for _ in range(B)]
    avals=[1.5,2.,3.,4.];H={}
    for av in avals:
        for h in HIST:
            dirs=[FU/f'a1_5x5_T1.8/a{av:g}_{h}/s_{s}' for s in SEEDS] if av<4 else [REC/f'campaign_5x5_coldlong_20261122/aend4_T1.8/hist/s_{s}' for s in SEEDS]
            r=load(dirs);assert len(r['norm'])==n;H[(av,h)]=r
    # Gibbs curve replicas per a (independent of the vector bootstrap)
    cur={}
    for av in avals:
        if av<4:
            ng=len(load(GIBBS[av])['T0.8/norm']) if 'T0.8/norm' in load(GIBBS[av]) else None
            G0=load(GIBBS[av]);ng=len(next(v for k,v in G0.items() if k.endswith('/norm')))
            cur[av]=[tpq_curve(av,np.arange(ng))]+[tpq_curve(av,rng.integers(0,ng,ng)) for _ in range(B)]
        else:
            c=json.loads((C5/'analysis/detector_calibration_aend4_T1.8_hybrid.json').read_text());G=load(c['gibbs']['dirs']);ng=len(next(v for k,v in G.items() if k.endswith('/norm')))
            Th,hr=hybrid_curves(c['gibbs']['hybrid']['file'],rng,B)
            cur[av]=[splice(gibbs_curves(G,i,GAP),(Th,hh)) for i,hh in zip([np.arange(ng)]+[rng.integers(0,ng,ng) for _ in range(B)],hr)]
    vals={}
    for (av,h),r in H.items():
        vals[(av,h)]=np.array([reading(r['norm'][i].sum(),r[f'{h}/energy'][i].sum(),*r[f'{h}/stopped'][i].sum(0),cur[av][k]) for k,i in enumerate(vreps)])
    nul={}
    for av,dirs in NULL.items():
        N=load(dirs);m=len(N['norm']);nr=[np.arange(m)]+[rng.integers(0,m,m) for _ in range(B)]
        nul[av]=np.array([reading(N['norm'][i].sum(),N['energy'][i].sum(),*N['stopped'][i].sum(0),cur[av][k]) for k,i in enumerate(nr)])
    ms=lambda v:[float(v[0]),float(np.nanstd(v[1:],ddof=1))]
    names=['beta_op','energy','T_det','T_E','T_det_minus_T_E']
    out=dict(note=__doc__.split('\n\n')[0],T0=1.8,seeds=SEEDS,a_values=avals,names=names,
             gibbs=dict({f'{av:g}':dict(temperatures=cur[av][0][0].tolist(),vectors_dirs=[str(d) for d in GIBBS.get(av,[])]) for av in avals}),
             histories={},null={},contrasts={},steps={})
    for (av,h),v in vals.items():
        out['histories'].setdefault(h,{})[f'{av:g}']=dict({nm:ms(v[:,j]) for j,nm in enumerate(names)},H_at_a=0.1*(4/av)**Q[h],
                                                         fraction_outside_grid=float(np.mean(~np.isfinite(v[1:,2]))))
    for av,v in nul.items():out['null'][f'{av:g}']=dict({nm:ms(v[:,j]) for j,nm in enumerate(names)},vectors=len(load(NULL[av])['norm']))
    for av in avals:
        for x,y in [('matter','dark_energy'),('radiation','dark_energy'),('radiation','matter')]:
            d=vals[(av,x)]-vals[(av,y)];out['contrasts'][f'{av:g}/{x}-{y}']=dict(T_det=ms(d[:,2]),T_E=ms(d[:,3]),T_det_minus_T_E=ms(d[:,4]))
        if av in nul:
            for h in HIST:
                d=vals[(av,h)][:,4]-nul[av][:,4];out['contrasts'][f'{av:g}/{h}-null']=dict(T_det_minus_T_E=ms(d))
    for h in HIST:
        for a1,a2 in zip(avals[:-1],avals[1:]):
            d=vals[(a2,h)]-vals[(a1,h)];out['steps'][f'{h}/{a1:g}->{a2:g}']=dict(T_det=ms(d[:,2]),T_E=ms(d[:,3]))
    Path(a.out).write_text(json.dumps(out,indent=1));print('saved',a.out)
    for h in HIST:
        print(h)
        for av in avals:
            x=out['histories'][h][f'{av:g}']
            print(f"  a={av:<4g} H={x['H_at_a']:.4f}  T_det {x['T_det'][0]:.3f}({x['T_det'][1]:.3f})  T_E {x['T_E'][0]:.3f}({x['T_E'][1]:.3f})  gap {x['T_det_minus_T_E'][0]:+.3f}({x['T_det_minus_T_E'][1]:.3f})  outside {x['fraction_outside_grid']:.2f}")
    for av,x in out['null'].items():print(f"null a={av}: T_det {x['T_det'][0]:.3f}({x['T_det'][1]:.3f}) T_E {x['T_E'][0]:.3f}({x['T_E'][1]:.3f}) gap {x['T_det_minus_T_E'][0]:+.3f}({x['T_det_minus_T_E'][1]:.3f})")
    for k,x in out['contrasts'].items():print(f"  {k:26s} "+' '.join(f"{q} {v[0]:+.3f}({v[1]:.3f})" for q,v in x.items()))
    for k,x in out['steps'].items():print(f"  step {k:26s} T_det {x['T_det'][0]:+.3f}({x['T_det'][1]:.3f}) T_E {x['T_E'][0]:+.3f}({x['T_E'][1]:.3f})")
    for av in avals:print(f"Gibbs T grid a={av:g}: {cur[av][0][0].min():.2f}-{cur[av][0][0].max():.2f}")


if __name__=='__main__':
    main()
