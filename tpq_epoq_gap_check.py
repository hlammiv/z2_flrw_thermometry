"""Checks of the 4x4 TPQ - ErhoOQ beta_op difference at T0 = 1.1 (results.tex, sec. results_prep).

(a) The ErhoOQ magnetic-basis sampler targets R_M = T^M with, in the electric (simulator) basis,
    T = exp(eps Jb sum X / 2) exp(-eps E) exp(eps Jb sum X / 2), eps = beta / M
    (magnetic_transfer_density, Hadamard rotated). Random vectors phi = T^(M/2) r give Tr R_M B without
    any Markov chain, so the readout of phi is the exact target of the sampler up to random-vector noise.
(b) The TPQ states exp(-beta H / 2) r from expm_multiply (thermal_estimators.tpq) are compared with a
    Taylor-series reference (substeps of norm < 1, 40 terms each).

The same r is used for TPQ, R_16 and R_32, so the beta_op differences are paired. Readout: the exact
(shot-free) columns of large_thermal.evaluate with the configuration of results/epoq_4x4_T1.1.

  python3 tpq_epoq_gap_check.py --check3   # dense 3x3 test of T^M against magnetic_transfer_density
  python3 tpq_epoq_gap_check.py --vectors 64 --out ../results/tpq_epoq_gap_4x4
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator,expm_multiply
from square_probe import Patch
from large_thermal import evaluate,full_config
from thermal_estimators import magnetic_transfer_density

CONFIG=dict(size=4,temperature=1.1,history='matter',h0=.2,detector_start=.5,detector_stop=1.5,gap=2.8,
            coupling=.08,probe='plaquette',je=.35,jb=2.)


def xexp(p,v,c):
    """exp(c sum_p X_p) v in the electric basis."""
    ch,sh=np.cosh(c),np.sinh(c)
    for perm in p.perms:v=ch*v+sh*v[perm]
    return v


def slice_power(p,v,beta,m,power):
    """T^power v, T = exp(eps Jb sumX/2) exp(-eps E) exp(eps Jb sumX/2), eps = beta/m."""
    eps=beta/m;d=np.exp(-eps*p.electric)[:,None]
    for _ in range(power):v=xexp(p,d*xexp(p,v,.5*eps*p.jb),.5*eps*p.jb)
    return v


def expm_tpq(p,beta,r):
    def action(x):return -.5*beta*p.h_action(0,x,0)
    op=LinearOperator((p.d,p.d),matvec=action,matmat=action,rmatvec=action,dtype=np.complex128)
    return expm_multiply(op,r,traceA=0.)


def taylor(p,beta,r,terms=40):
    norm=abs(p.electric).max()+p.jb*p.n;steps=int(np.ceil(.5*beta*norm))+1;h=-.5*beta/steps
    v=r.copy()
    for _ in range(steps):
        term=v.copy();out=v.copy()
        for k in range(1,terms+1):
            term=h*p.h_action(0,term,0)/k;out=out+term
        v=out
    return v,steps


def check3():
    p=Patch(3,3,je=.35,jb=2.);beta=1/1.1;n=p.n
    from scipy.linalg import hadamard
    h=hadamard(p.d)/np.sqrt(p.d)
    for m in [8,16]:
        dense=slice_power(p,np.eye(p.d,dtype=complex),beta,m,m).real
        ref=h@magnetic_transfer_density(p,beta,m)@h
        print(f'3x3 M={m}: max |T^M - H R_M H| / max |R_M| = {abs(dense-ref).max()/abs(ref).max():.2e}')
    e,v=np.linalg.eigh(p.dense_h());r=np.random.default_rng(1).normal(size=(p.d,4))+0j
    exact=(v*np.exp(-.5*beta*e))@v.T@r
    for name,x in [('expm_multiply',expm_tpq(p,beta,r)),('taylor',taylor(p,beta,r)[0])]:
        print(f'3x3 {name}: relative error vs dense {np.linalg.norm(x-exact)/np.linalg.norm(exact):.2e}')


def ratio(rec):
    """beta_op from mean records (columns as large_thermal exact records)."""
    m=rec.mean(axis=0);return np.log(m[5:7].sum()/m[3:5].sum())/CONFIG['gap']


def jack(fn,n):
    vals=np.array([fn(np.delete(np.arange(n),i)) for i in range(n)])
    return float(np.sqrt((n-1)/n*np.sum((vals-vals.mean())**2)))


def run(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    p=Patch(4,4,je=CONFIG['je'],jb=CONFIG['jb']);beta=1/CONFIG['temperature'];c=full_config(CONFIG)
    rng=np.random.default_rng(a.seed);names=['TPQ','R16','R32'];recs={k:[] for k in names};errs=[]
    npz=out/'records.npz'
    if npz.exists():
        z=np.load(npz);recs={k:list(z[k]) for k in names};errs=list(z['taylor_rel_err'])
        for _ in range(len(errs)//a.batch):rng.normal(size=(p.d,a.batch));rng.normal(size=(p.d,a.batch))
        print('resumed at',len(errs),'vectors',flush=True)
    t0=time.perf_counter()
    while len(errs)<a.vectors:
        r=(rng.normal(size=(p.d,a.batch))+1j*rng.normal(size=(p.d,a.batch)))/np.sqrt(2*p.d)
        psi=expm_tpq(p,beta,r);ref,_=taylor(p,beta,r)
        errs.extend(np.linalg.norm(psi-ref,axis=0)/np.linalg.norm(ref,axis=0))
        for k,x in [('TPQ',psi),('R16',slice_power(p,r,beta,16,8)),('R32',slice_power(p,r,beta,32,16))]:
            recs[k].extend(evaluate(p,x,.04,1,np.random.default_rng(0),c)[1])
        np.savez(npz,taylor_rel_err=np.array(errs),**{k:np.array(v) for k,v in recs.items()})
        n=len(errs);R={k:np.array(v) for k,v in recs.items()}
        summ=dict(vectors=n,seed=a.seed,config=CONFIG,dt=.04,readout='exact (shot-free) columns',
                  taylor_rel_err_max=float(max(errs)),
                  beta_op={k:[float(ratio(R[k])),jack(lambda i,k=k:ratio(R[k][i]),n)] for k in names},
                  paired={f'{k}-TPQ':[float(ratio(R[k])-ratio(R['TPQ'])),jack(lambda i,k=k:ratio(R[k][i])-ratio(R['TPQ'][i]),n)]
                          for k in ['R16','R32']},
                  reference=dict(TPQ_merged=[0.04000,0.00068],ErhoOQ_merged=[0.03484,0.00239],note='results/epoq_4x4_T1.1/merged_final, exact readout'),
                  seconds=time.perf_counter()-t0)
        (out/'summary.json').write_text(json.dumps(summ,indent=1))
        print(f"{n} vectors  {time.perf_counter()-t0:.0f}s  taylor err max {max(errs):.1e}  "
              +'  '.join(f"{k} {v[0]:.5f}({v[1]:.5f})" for k,v in summ['beta_op'].items())+'  '
              +'  '.join(f"{k} {v[0]:+.5f}({v[1]:.5f})" for k,v in summ['paired'].items()),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--check3',action='store_true');ap.add_argument('--vectors',type=int,default=64)
    ap.add_argument('--batch',type=int,default=8);ap.add_argument('--seed',type=int,default=20261128)
    ap.add_argument('--out',default='../results/tpq_epoq_gap_4x4');a=ap.parse_args()
    check3() if a.check3 else run(a)
