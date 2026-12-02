"""4x4 follow-up analysis at a_end = 4: detector calibration with the exact-sector adiabatic null (A3), the gap/tau scan
at T0 = 1.8 (A5) and the crossover-matched histories (A2), all on the stopped protocol.

Inputs (results/lenore_followups_20261130):
  gibbs_4x4_aend4/g{gap}_t{tau}        TPQ Gibbs curves of H(4) (128 vectors at 2.8/4, 64 otherwise)
  hist_4x4_aend4_T{T0}/H0.1            64 history vectors, H(4) = 0.1, Delta = 2.8, tau = 4
  hist_4x4_aend4_T1.8/gapscan_g*_t*    the same 64 vectors (same seed) read at other Delta, tau
  hist_4x4_aend4_T{T0}/cross_Hc{H}_{h} histories with H(a_c = 1.37) = H, one history per run, same seed
  null_4x4_aend4_T{T0}[_tau4|_tau8]    sector-resolved adiabatic null, 64 sampled vectors; 'stopped' is the run's own
                                       setting, 'stopped_g{gap}_t{tau}' the extra settings
Every history run uses seed 20261331, so all histories and settings at one T0 start from the same 64 TPQ vectors and
their contrasts are paired. Errors: one bootstrap over the 64 history vectors shared by every history and setting at a
T0; independent bootstraps over the Gibbs vectors and over the null vectors. T_det and T_E come from inverting the
Gibbs beta_op and energy curves of the same setting (linear interpolation, no extrapolation).

  python3 analysis_4x4.py --out ../results/lenore_followups_20261130/analysis_4x4/followups_4x4.json
"""
import argparse,json
from pathlib import Path
import numpy as np
from detector_calibration import load,gibbs_curves,invert,config,HIST

ROOT=Path(__file__).resolve().parent.parent;F=ROOT/'results/lenore_followups_20261130'
T0S=[1.8,1.4,1.1];GAPS=[1.4,2.1,2.8,3.5,4.2,5.6];TAUS=[4.,8.];HCS=[0.5,0.85]
NAMES=['beta_op','energy','T_det','T_E','T_det_minus_T_E']


def null_record(T0,g,t):
    """(norm, energy, stopped) of the null at setting (g, t)."""
    if T0!=1.8:
        assert (g,t)==(2.8,4.);d=F/f'null_4x4_aend4_T{T0:g}';k='stopped'
    else:
        d=F/f'null_4x4_aend4_T1.8_tau{t:g}';c=config(d)
        k='stopped' if np.isclose(c['gap'],g) and np.isclose(c['tau'],t) else f'stopped_g{g:g}_t{t:g}'
    c=config(d);assert k!='stopped' or (np.isclose(c['tau'],t) and np.isclose(c['gap'],g)),(d,c)
    assert k=='stopped' or f'{g:g}:{t:g}' in c['extra_settings'],(d,k)
    r=dict(np.load(d/'adiabatic_records.npz'));return r['norm'],r['energy'],r[k],str(d),k


def hist_dir(T0,g,t,cross=None,h=None):
    if cross is not None:return F/f'hist_4x4_aend4_T{T0:g}/cross_Hc{cross:g}_{h}'
    return F/f'hist_4x4_aend4_T{T0:g}/H0.1' if (g,t)==(2.8,4.) else F/f'hist_4x4_aend4_T{T0:g}/gapscan_g{g:g}_t{t:g}'


def reading(w,e,ud,cv,g):
    T,E,B=cv;up,dn=ud;b=np.log(dn/up)/g;s=np.argsort(E);TE=float(np.interp(e/w,E[s],T[s],left=np.nan,right=np.nan))
    Td=invert(b,B,T);return np.array([b,e/w,Td,TE,Td-TE])


def ms(v):return [float(v[0]),float(np.nanstd(v[1:],ddof=1))]


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--out',required=True)
    ap.add_argument('--bootstrap',type=int,default=1000);ap.add_argument('--seed',type=int,default=41);a=ap.parse_args()
    rng=np.random.default_rng(a.seed);B=a.bootstrap
    # Gibbs curve replicas per setting
    cur={}
    for g in GAPS:
        for t in TAUS:
            d=F/f'gibbs_4x4_aend4/g{g:g}_t{t:g}';c=config(d);assert np.isclose(c['gap'],g) and np.isclose(c['tau'],t) and np.isclose(c['a_end'],4.)
            G=load([d]);ng=len(next(v for k,v in G.items() if k.endswith('/norm')))
            cur[(g,t)]=dict(n=ng,reps=[gibbs_curves(G,i,g) for i in [np.arange(ng)]+[rng.integers(0,ng,ng) for _ in range(B)]])
    out=dict(note=__doc__.split('\n\n')[0],names=NAMES,bootstrap=B,
             gibbs={f'g{g:g}_t{t:g}':dict(vectors=v['n'],T=v['reps'][0][0].tolist(),energy=v['reps'][0][1].tolist(),beta_op=v['reps'][0][2].tolist())
                    for (g,t),v in cur.items()},rows=[])
    for T0 in T0S:
        settings=[(g,t) for g in GAPS for t in TAUS] if T0==1.8 else [(2.8,4.)]
        runs=[(g,t,None,h) for g,t in settings for h in HIST]+[(2.8,4.,hc,h) for hc in HCS for h in HIST]
        recs={};n=None
        for g,t,hc,h in runs:
            d=hist_dir(T0,g,t,hc,h);c=config(d);assert np.isclose(c['gap'],g) and np.isclose(c['tau'],t) and np.isclose(c['temperature'],T0)
            if d not in recs:recs[d]=load([d])
            n=n or len(recs[d]['norm']);assert len(recs[d]['norm'])==n
        vreps=[np.arange(n)]+[rng.integers(0,n,n) for _ in range(B)]   # shared by every history and setting at this T0
        V={}
        for g,t,hc,h in runs:
            r=recs[hist_dir(T0,g,t,hc,h)];reps=cur[(g,t)]['reps']
            V[(g,t,hc,h)]=np.array([reading(r['norm'][i].sum(),r[f'{h}/energy'][i].sum(),r[f'{h}/stopped'][i].sum(0),reps[k],g) for k,i in enumerate(vreps)])
        for g,t in settings:
            w,e,st,nd,nk=null_record(T0,g,t);m=len(w);nr=[np.arange(m)]+[rng.integers(0,m,m) for _ in range(B)];reps=cur[(g,t)]['reps']
            V[(g,t,'null')]=np.array([reading(w[i].sum(),e[i].sum(),st[i].sum(0),reps[k],g) for k,i in enumerate(nr)])
            row=dict(T0=T0,gap=g,tau=t,crossover=None,gibbs_vectors=cur[(g,t)]['n'],history_vectors=n,null_vectors=m,null=dict({q:ms(V[(g,t,'null')][:,j]) for j,q in enumerate(NAMES)},source=nd,key=nk),
                     histories={},contrasts={})
            for h in HIST:
                v=V[(g,t,None,h)];row['histories'][h]=dict({q:ms(v[:,j]) for j,q in enumerate(NAMES)},fraction_outside_grid=float(np.mean(~np.isfinite(v[1:,2]))))
                row['contrasts'][f'{h}-null']=dict(T_det_minus_T_E=ms(v[:,4]-V[(g,t,'null')][:,4]))
            for x,y in [('matter','dark_energy'),('radiation','dark_energy'),('radiation','matter')]:
                d=V[(g,t,None,x)]-V[(g,t,None,y)];row['contrasts'][f'{x}-{y}']=dict(T_det=ms(d[:,2]),T_E=ms(d[:,3]),T_det_minus_T_E=ms(d[:,4]))
            out['rows'].append(row)
        for hc in HCS:
            row=dict(T0=T0,gap=2.8,tau=4.,crossover=hc,histories={},contrasts={})
            for h in HIST:
                v=V[(2.8,4.,hc,h)];row['histories'][h]=dict({q:ms(v[:,j]) for j,q in enumerate(NAMES)},hubble_at_a_end=config(hist_dir(T0,2.8,4.,hc,h))['hubble'],
                                                             fraction_outside_grid=float(np.mean(~np.isfinite(v[1:,2]))))
                row['contrasts'][f'{h}-null']=dict(T_det_minus_T_E=ms(v[:,4]-V[(2.8,4.,'null')][:,4]))
            for x,y in [('matter','dark_energy'),('radiation','dark_energy'),('radiation','matter')]:
                d=V[(2.8,4.,hc,x)]-V[(2.8,4.,hc,y)];row['contrasts'][f'{x}-{y}']=dict(T_det=ms(d[:,2]),T_E=ms(d[:,3]),T_det_minus_T_E=ms(d[:,4]))
            out['rows'].append(row)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(out,indent=1));print('saved',a.out)
    f=lambda x:f'{x[0]:+.3f}({x[1]*1000:.0f})'
    for r in out['rows']:
        lab=f"T0={r['T0']} g={r['gap']} tau={r['tau']:g}"+(f" Hc={r['crossover']}" if r['crossover'] else '')
        nl=f"  null gap {f(r['null']['T_det_minus_T_E'])}" if 'null' in r else ''
        print(lab+nl)
        for h,x in r['histories'].items():
            print(f"   {h:11s} T_det {x['T_det'][0]:.3f}({x['T_det'][1]*1000:.0f}) T_E {x['T_E'][0]:.3f}({x['T_E'][1]*1000:.0f}) gap {f(x['T_det_minus_T_E'])} -null {f(r['contrasts'][h+'-null']['T_det_minus_T_E'])} out {x['fraction_outside_grid']:.2f}")
        print(f"   rad-mat gap {f(r['contrasts']['radiation-matter']['T_det_minus_T_E'])}  T_det {f(r['contrasts']['radiation-matter']['T_det'])}")


if __name__=='__main__':
    main()
