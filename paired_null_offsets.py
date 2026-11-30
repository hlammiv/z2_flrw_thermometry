"""Paired bootstrap of the 5x5 a_end = 4 null offsets T_det - T_E across T0 = 1.8, 1.4, 1.1.

The three nulls share seeds 601-616 (same random vectors), so one vector resample is applied at every T0.
Uses the detector_calibration.py functions with the same Gibbs (gibbs_aend4 s_411, s_412) and hybrid curve.

  python3 paired_null_offsets.py
"""
import sys,numpy as np
from pathlib import Path
sys.path.insert(0,'.')
from detector_calibration import load,gibbs_curves,hybrid_curves,splice,invert
R=Path('../results/lenore_20261117/campaign_5x5_overnight/records/campaign_5x5_coldlong_20261122')
G=load(sorted((R/'gibbs_aend4').glob('s_41[12]')));gap=2.8
n=len(next(v for k,v in G.items() if k.endswith('/norm')))
rng=np.random.default_rng(5);B=2000
greps=[np.arange(n)]+[rng.integers(0,n,n) for _ in range(B)]
Th,hr=hybrid_curves(R/'gibbs_hybrid_aend4/hybrid_gibbs.json',rng,B)
gc=[splice(gibbs_curves(G,i,gap),(Th,h)) for i,h in zip(greps,hr)]
T0=['1.8','1.4','1.1'];rec={T:load(sorted((R/f'aend4_T{T}/null').glob('samples_s*'))) for T in T0}
m=len(rec['1.8']['norm']);reps=[np.arange(m)]+[rng.integers(0,m,m) for _ in range(B)]   # SAME vector resample at every T0
def off(r,i,g):
    w=r['norm'][i].sum();e=r['energy'][i].sum()/w;up,dn=r['stopped'][i].sum(0);b=np.log(dn/up)/gap;Tg,Eg,Bg=g
    s=np.argsort(Eg);return invert(b,Bg,Tg)-np.interp(e,Eg[s],Tg[s])
v={T:np.array([off(rec[T],reps[k],gc[k]) for k in range(B+1)]) for T in T0}
for T in T0:print(f'T0={T}: {v[T][0]:+.4f}({np.nanstd(v[T][1:],ddof=1):.4f})')
for a,b in [('1.8','1.4'),('1.8','1.1'),('1.4','1.1')]:
    d=v[a]-v[b];print(f'{a}-{b}: {d[0]:+.4f}({np.nanstd(d[1:],ddof=1):.4f})  corr {np.corrcoef(v[a][1:],v[b][1:])[0,1]:.2f}')
x=np.array([1.8,1.4,1.1]);sl=np.array([np.polyfit(x,[v[T][k] for T in T0],1)[0] for k in range(B+1)])
print(f'slope d(offset)/dT0: {sl[0]:+.4f}({np.nanstd(sl[1:],ddof=1):.4f})')
