"""TPQ filter success probability and EPoQ matching probability, from data already on disk (no new runs).

TPQ on a device needs the non-unitary filter F = exp(-(H - E0)/2T) applied to a random state r
(E[r r^dag] = 1/d). By postselection it succeeds with probability

    p_succ = |F r|^2 = Tr exp(-(H - E0)/T) / d        (on average over r)
           = <norm> exp(E0/T),

where <norm> = |exp(-H/2T) r|^2 is exactly the TPQ norm our runs record (E|r|^2 = 1). E0 is the ground energy of
H(a = 1).

EPoQ prepares basis states or (|i> +- |j>)/sqrt(2); its normalisation is resolved only by matching endpoints
(probability p_match), and its shot overhead per resolved sample relative to TPQ scales as about 1/p_match^2
(epoq_budget_findings.md). At L = 3 p_match is computed exactly: Tr R / sum_ij R_ij, R = e^{-H/T} in the
magnetic basis.

The JSON also lists a nominal polynomial degree (Sachdeva-Vishnoi bound) and amplitude-amplification round count.
These are reference values only, not a resource estimate: no circuit, T-count or hardware cost model is
included, and no end-to-end comparison is implied.

Inputs: TPQ history record directories (their `norm` field is the TPQ norm at H(1), T0), ground energies
(Lanczos files `lanczos_a1_*.npz`, or exact at L = 3), and the measured p_match values.
  python3 prep_cost.py --out prep_cost.json
"""
import argparse,glob,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
REC=ROOT/'results/lenore_20261117/campaign_5x5_overnight/records'
P_MATCH={3:0.061,4:150/16384}         # magnetic-basis EPoQ, T0 = 1.8, a = 1, M = 16 slices (NEXT_STEPS.md)
EPS=1e-3


def ground_3x3_and_trace(T,je=.35,jb=2.):
    """Exact L = 3: ground energy, TPQ filter success Tr e^{-(H-E0)/T}/d, and the EPoQ matching probability
    Tr R / sum_ij R_ij with R = e^{-H/T} in the magnetic (Hadamard-rotated) basis (continuum Euclidean time)."""
    from matrix_free import FreePatch
    from scipy.linalg import expm
    p=FreePatch(3,3,je=je,jb=jb,backend='numpy',low_bits=0)
    H=p.h_action(0,np.eye(p.d),0).real;H=(H+H.T)/2;e=np.linalg.eigvalsh(H)
    n=int(np.log2(p.d));h=np.array([[1,1],[1,-1]])/np.sqrt(2);W=np.array([[1.]])
    for _ in range(n):W=np.kron(W,h)
    R=W@expm(-H/T)@W
    return e.min(),float(np.mean(np.exp(-(e-e.min())/T))),float(np.trace(R)/R.sum())


def lam(L,je=.35,jb=2.):
    """LCU normalisation sum |coefficients| of H(1): 4L boundary Z terms, 2L(L-1) internal ZZ terms, L^2 X terms."""
    return je*(4*L+2*L*(L-1))+L*L*jb


def norms(dirs):
    return np.concatenate([np.load(f)['norm'] for d in dirs for f in sorted(Path(d).glob('batch_????.npz'))])


def lanczos_ground(pattern):
    fs=sorted(glob.glob(pattern));return min(float(np.load(f)['e'].min()) for f in fs) if fs else None


def degree(T,w):
    b=w/(2*T);L=np.log(1/EPS);return int(np.ceil(np.sqrt(2*max(b,L)*L)+L)),int(b+60)


def row(L,T,p_succ,p_succ_se,w,nvec,pm=None):
    N=L*L;dq,dc=degree(T,w)
    r=dict(L=L,plaquettes=N,T0=T,vectors=nvec,p_succ=p_succ,p_succ_se=p_succ_se,ln_inv_p_per_plaquette=float(-np.log(p_succ)/N),
           amplified_filter_calls=float(np.pi/(4*np.sqrt(p_succ))),qsvt_degree=dq,classical_chebyshev_terms=dc,lcu_lambda=w)
    if pm is None and L in P_MATCH and abs(T-1.8)<1e-9:pm=P_MATCH[L]
    if pm is not None:
        r.update(p_match=pm,ln_inv_p_match_per_plaquette=float(-np.log(pm)/N),epoq_relative_shot_factor=float(1/pm**2))
    return r


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--out',default=str(ROOT/'results/lenore_20261117/campaign_5x5_overnight/analysis/prep_cost.json'))
    a=ap.parse_args();rows=[]
    for T in [1.8,1.4,1.1]:
        E0,ps,pm=ground_3x3_and_trace(T);rows.append(row(3,T,ps,0.,lam(3),'exact',pm))
    for L,T,dirs,gpat in [(4,1.8,sorted(glob.glob(str(ROOT/'results/lenore_20261117/history_tpq_4x4_dt002/s*'))),str(ROOT/'results/local_20261120/function_null_pipeline_4x4_v2/lanczos_a1_*.npz')),
                          (5,1.8,sorted(glob.glob(str(REC/'hist/s_*'))),str(REC/'campaign_5x5_20261120/null/lanczos_a1_*.npz')),
                          (5,1.4,sorted(glob.glob(str(REC/'campaign_5x5_coldlong_20261122/aend4_T1.4/hist/s_*'))),str(REC/'campaign_5x5_20261120/null/lanczos_a1_*.npz')),
                          (5,1.1,sorted(glob.glob(str(REC/'campaign_5x5_coldlong_20261122/aend4_T1.1/hist/s_*'))),str(REC/'campaign_5x5_20261120/null/lanczos_a1_*.npz'))]:
        E0=lanczos_ground(gpat);n=norms(dirs) if dirs else np.array([])
        if E0 is None or not len(n):print(f'skip L={L} T={T}: missing data');continue
        f=n*np.exp(E0/T)
        rows.append(row(L,T,float(f.mean()),float(f.std(ddof=1)/np.sqrt(len(f))),lam(L),len(f)))
    print(' L  T0   vectors  p_succ(TPQ filter)   ln(1/p)/N   nominal AA  nominal deg | p_match  ln(1/p_m)/N  1/p_m^2')
    for r in rows:
        print(f" {r['L']}  {r['T0']:.1f}  {str(r['vectors']):>7s}  {r['p_succ']:.3e}({r['p_succ_se']:.1e})  {r['ln_inv_p_per_plaquette']:.3f}    {r['amplified_filter_calls']:9.3g}  {r['qsvt_degree']:5d}"
              +(f"     | {r['p_match']:.4f}  {r['ln_inv_p_match_per_plaquette']:.3f}       {r['epoq_relative_shot_factor']:.3g}" if 'p_match' in r else ''))
    Path(a.out).write_text(json.dumps(dict(rows=rows,eps=EPS,notes=__doc__),indent=1));print('saved',a.out)


if __name__=='__main__':
    main()
