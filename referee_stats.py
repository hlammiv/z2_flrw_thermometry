"""Statistics follow-ups to the referee report on the 5x5 a_end = 4 results (existing records only, no new runs).

(a) T_det - T_E of each history minus that of the function-based null, with the history vectors, the null vectors
    and the Gibbs/hybrid curve resampled in one bootstrap (the curve replica shared by history and null, as it is in
    the measurement), instead of adding independent errors in quadrature.
(b) The same differences with a jackknife error over history vectors and a Student-t p value (n_hist - 1 dof),
    since the history sets have only 8 or 16 vectors.
(c) A global test per history over a reduced set of observables (history minus null): per-observable Student-t
    tests (jackknife over history vectors, bootstrap over null vectors, n_hist - 1 dof) and a Bonferroni-corrected
    smallest p value. A chi^2 with a covariance estimated from 8 vectors in 7 dimensions would be badly inflated.
(d) The "during" protocol: beta_op of each history with the window centred on a = a_end while the expansion
    continues, and the paired during - stopped difference on the same vectors. The null has no during record, so
    there is no calibration and no null reference for this protocol.

  python3 referee_stats.py --out ../results/lenore_20261117/campaign_5x5_overnight/analysis/referee_stats_aend4.json
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0,str(Path(__file__).parent))
from detector_calibration import load,gibbs_curves,hybrid_curves,splice,invert

C5=Path(__file__).resolve().parent.parent/'results/lenore_20261117/campaign_5x5_overnight'
R=C5/'records/campaign_5x5_coldlong_20261122'
HIST=['dark_energy','matter','radiation'];GAP=2.8
REDUCED=['plaquette','electric','Wilson_2x2','Y_center','Wilson_2x2_centred','Wilson_3x3']   # 'plaquette' is the probe plaquette X_c (square_probe.Patch.observables)


def offset(w,e,up,dn,g):
    Tg,Eg,Bg=g;b=np.log(dn/up)/GAP;s=np.argsort(Eg);return invert(b,Bg,Tg)-float(np.interp(e/w,Eg[s],Tg[s],left=np.nan,right=np.nan))


def hist_off(r,h,i,g):return offset(r['norm'][i].sum(),r[f'{h}/energy'][i].sum(),*r[f'{h}/stopped'][i].sum(0),g)
def null_off(r,i,g):return offset(r['norm'][i].sum(),r['energy'][i].sum(),*r['stopped'][i].sum(0),g)


def reduced_vec(r,i,names,key):
    w=r['norm'][i].sum();o=r[key][i].sum(0)/w;dn=r[key.replace('obs','stopped')][i].sum(0)[1]/w
    return np.r_[[o[names.index(n)] for n in REDUCED],np.log(dn)]


def run(T0,a,rng):
    c=json.loads((C5/f'analysis/detector_calibration_aend4_T{T0}_hybrid.json').read_text())
    G=load(c['gibbs']['dirs']);n=len(next(v for k,v in G.items() if k.endswith('/norm')));B=a.bootstrap
    greps=[np.arange(n)]+[rng.integers(0,n,n) for _ in range(B)]
    Th,hr=hybrid_curves(c['gibbs']['hybrid']['file'],rng,B);gc=[splice(gibbs_curves(G,i,GAP),(Th,h)) for i,h in zip(greps,hr)]
    H=load(c['hist']['dirs']);N=load(sorted((R/f'aend4_T{T0}/null').glob('samples_s*')))
    nh,nn=len(H['norm']),len(N['norm']);hr_=[np.arange(nh)]+[rng.integers(0,nh,nh) for _ in range(B)]
    nr_=[np.arange(nn)]+[rng.integers(0,nn,nn) for _ in range(B)]
    names=json.loads((C5/f'coldlong/aend4_T{T0}/analysis/history_scaling_H0.1.json').read_text())['observable_names']
    out=dict(T0=T0,vectors=dict(history=nh,null=nn,gibbs=n),histories={})
    null=np.array([null_off(N,nr_[k],gc[k]) for k in range(B+1)])
    out['null_offset']=[float(null[0]),float(np.nanstd(null[1:],ddof=1))]
    for h in HIST:
        hv=np.array([hist_off(H,h,hr_[k],gc[k]) for k in range(B+1)]);d=hv-null
        # (b) jackknife over history vectors (null and curve at their central values)
        jk=np.array([hist_off(H,h,np.delete(np.arange(nh),j),gc[0]) for j in range(nh)])
        se_h=np.sqrt((nh-1)/nh*np.sum((jk-jk.mean())**2));se_n=out['null_offset'][1]
        se=float(np.hypot(se_h,se_n));t=float(d[0]/se);p=float(2*stats.t.sf(abs(t),nh-1))
        # (c) reduced observables, history minus null
        # A chi^2 with a covariance estimated from 8 vectors in 7 dimensions is badly inflated (Hotelling factor
        # (n-1)p/(n-p)), so per observable: jackknife over history vectors, bootstrap over null vectors, Student t
        # with n_hist - 1 dof, and a Bonferroni-corrected smallest p.
        d0=reduced_vec(H,np.arange(nh),names,f'{h}/obs')-reduced_vec(N,np.arange(nn),names,'obs')
        jv=np.array([reduced_vec(H,np.delete(np.arange(nh),j),names,f'{h}/obs') for j in range(nh)])
        seh=np.sqrt((nh-1)/nh*np.sum((jv-jv.mean(0))**2,axis=0))
        sen=np.std([reduced_vec(N,nr_[k],names,'obs') for k in range(1,B+1)],axis=0,ddof=1)
        tz=d0/np.hypot(seh,sen);pz=2*stats.t.sf(np.abs(tz),nh-1)
        # (d) during protocol
        bd=lambda i,key:np.log(H[key][i].sum(0)[1]/H[key][i].sum(0)[0])/GAP
        dur=np.array([bd(hr_[k],f'{h}/during') for k in range(B+1)]);stp=np.array([bd(hr_[k],f'{h}/stopped') for k in range(B+1)])
        out['histories'][h]=dict(
            offset_minus_null_joint=[float(d[0]),float(np.nanstd(d[1:],ddof=1))],
            offset_minus_null_jackknife_t=dict(estimate=float(d[0]),se=se,t=t,dof=nh-1,p_two_sided=p),
            global_test=dict(observables=REDUCED+['ln_P_down'],difference=d0.tolist(),t=tz.tolist(),dof=nh-1,p=pz.tolist(),
                        min_p=float(pz.min()),bonferroni_p=float(min(1,pz.min()*len(tz))),n_bonferroni_below_0p05=int(np.sum(pz*len(tz)<.05))),
            during=dict(beta_op_during=[float(dur[0]),float(np.std(dur[1:],ddof=1))],beta_op_stopped=[float(stp[0]),float(np.std(stp[1:],ddof=1))],
                        during_minus_stopped=[float(dur[0]-stp[0]),float(np.std(dur[1:]-stp[1:],ddof=1))]))
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--out',required=True)
    ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--seed',type=int,default=7);a=ap.parse_args()
    rng=np.random.default_rng(a.seed);res=dict(note=__doc__.split('\n\n')[0],rows=[run(T,a,rng) for T in ['1.8','1.4','1.1']])
    for r in res['rows']:
        print(f"T0={r['T0']} vectors {r['vectors']} null offset {r['null_offset'][0]:+.3f}({r['null_offset'][1]:.3f})")
        for h,x in r['histories'].items():
            j=x['offset_minus_null_joint'];t=x['offset_minus_null_jackknife_t'];g=x['global_test'];d=x['during']
            print(f"  {h:11s} minus null {j[0]:+.3f}({j[1]:.3f}) jk {t['se']:.3f} t={t['t']:+.2f} p={t['p_two_sided']:.3g} | "
                  f"min t-test p {g['min_p']:.2g} bonf p={g['bonferroni_p']:.2g} n<0.05 {g['n_bonferroni_below_0p05']}/{len(g['t'])} | "
                  f"beta during {d['beta_op_during'][0]:.3f}({d['beta_op_during'][1]:.3f}) stopped {d['beta_op_stopped'][0]:.3f} d-s {d['during_minus_stopped'][0]:+.3f}({d['during_minus_stopped'][1]:.3f})")
    Path(a.out).write_text(json.dumps(res,indent=1));print('saved',a.out)


if __name__=='__main__':
    main()
