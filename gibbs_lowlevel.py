"""Hybrid Gibbs reference of the frozen H(a): exact low levels plus TPQ on their orthogonal complement.

  rho(T) ~ sum_j exp(-e_j/T) |v_j><v_j|  +  Q exp(-H/T) Q,     Q = 1 - sum_j |v_j><v_j|

The v_j are the saved Lanczos eigenvectors (`function_null_pipeline.py lanczos --save-vectors`; K levels per sector,
both rows of E). Q commutes with H, so the second term is sampled by TPQ vectors r projected with Q and then
filtered with exp(-H/2T): E_r[ (Q r)^dag e^{-H/T} (Q r) ] = Tr[Q e^{-H/T}] / d for E[r r^dag] = 1/d.

Phase `eigen` records, per eigenvector, its energy (checked against the Lanczos value), the observables of
history_tpq.observables and the stopped-protocol detector numerators. These are T-independent, so the low part at
any T is a reweighting. Phase `rest` records the same quantities for the projected TPQ vectors at each T. Phase
`combine` forms ratio estimators at any T on the rest grid, with a bootstrap over rest vectors only (the low part
has no sampling error). Its output has the gibbs_reference layout, so `detector_calibration.py`
can read it through `--hybrid`.

Backends: `gpu` (CuPy, gpu_backend; L = 5) or `cpu` (FreePatch NumPy; for tests at L <= 4).
  python3 gibbs_lowlevel.py eigen   --vectors-dir NULL_DIR --a 4 --outdir OUT --backend gpu
  python3 gibbs_lowlevel.py rest    --vectors-dir NULL_DIR --a 4 --outdir OUT --tpq 8 --seed 421 --temperatures 0.55 0.6 ... --backend gpu
  python3 gibbs_lowlevel.py combine --outdir OUT --temperatures 0.55 0.6 ...
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from function_null import SECTORS

T0=time.perf_counter()
def log(*x):print(f'[{time.perf_counter()-T0:8.0f} s]',*x,flush=True)
def tag(a):return f'{a:g}'


class Backend:
    def __init__(self,kind,L,je,jb_frozen,a):
        self.kind=kind
        if kind=='gpu':
            import cupy as cp,gpu_backend as gb;self.cp,self.gb=cp,gb;self.p=gb.GpuPatch(L,L,je=je,jb=jb_frozen)
        else:
            from matrix_free import FreePatch;self.p=FreePatch(L,L,je=je,jb=jb_frozen,backend='numpy',low_bits=0)
        from history_tpq import observables;self.obs=observables(self.p);self.d=self.p.d
        self.probe=None

    def stats(self,psi,args):
        """psi (d, m) complex NumPy: norm, <H>, observables, stopped detector numerators (unnormalised)."""
        probe=next(x for x in self.p.probes if x[0]==args.probe)
        if self.kind=='gpu':
            cp=self.cp;g=cp.asarray(psi);r=dict(norm=cp.sum(abs(g)**2,axis=0).get(),energy=self.p.energy(g,self.p.jb),obs=self.p.expect(g,self.obs))
            del g;r['stopped']=np.array(self.gb.detector(self.p,psi,0.,args.tau,0.,1.5,args.dt,args.gap,args.coupling,probe)).T
            cp.get_default_memory_pool().free_all_blocks();return r
        from history_tpq import expectations,detector
        p=self.p
        return dict(norm=np.sum(abs(psi)**2,axis=0),energy=np.sum(psi.conj()*p.h_action(0,psi,0),axis=0).real,
                    obs=expectations(p,psi,self.obs),stopped=np.array(detector(p,psi,0.,args.tau,0.,1.5,args.dt,args.gap,args.coupling,probe)).T)

    def filter(self,r,beta):
        """exp(-beta H/2) r for given columns r."""
        if self.kind=='gpu':
            cp,p=self.cp,self.p;from scipy.special import ive
            e=p.electric_cpu;lo,hi=e.min()-p.n*p.jb,e.max()+p.n*p.jb;c,w=(lo+hi)/2,(hi-lo)/2;b=beta*w/2;K=int(b+60)
            while ive(K,b)>1e-15:K+=20
            coef=np.array([(1. if k==0 else 2.)*ive(k,b)*(-1)**k for k in range(K)]);pref=np.exp(-beta*c/2+b)
            t0=cp.asarray(r);t1=(p.h_apply(t0,p.jb)-c*t0)/w;acc=coef[0]*t0+coef[1]*t1
            for k in range(2,K):p.cheb_step(t1,t0,p.jb,c,w);t0,t1=t1,t0;acc+=coef[k]*t1
            out=(pref*acc).get();del t0,t1,acc;cp.get_default_memory_pool().free_all_blocks();return out
        from scipy.sparse.linalg import LinearOperator,expm_multiply
        f=lambda x:-.5*beta*self.p.h_action(0,x,0)
        return expm_multiply(LinearOperator((self.d,self.d),matvec=f,matmat=f,rmatvec=f,dtype=complex),r,traceA=0.)


def sector_vectors(vd,a,s):
    z=np.load(Path(vd)/f'lanczos_a{tag(a)}_{s}.npz');V=np.load(Path(vd)/f'vectors_a{tag(a)}_{s}.npy')   # full load: column access is strided
    e=z['e'];return np.tile(e,V.shape[1]//len(e)),V


def frozen(args):
    return Backend(args.backend,args.size,args.je,args.jb/args.a**2,args.a)


def cmd_eigen(args):
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True);B=frozen(args);worst=0.
    for s in SECTORS:
        e,V=sector_vectors(args.vectors_dir,args.a,s);log(s,V.shape)
        for j in range(V.shape[1]):
            f=out/f'eig_{s}_{j:03d}.npz'
            if f.exists():continue
            r=B.stats(V[:,j:j+1].astype(complex),args);dev=abs(r['energy'][0]/r['norm'][0]-e[j]);worst=max(worst,dev)
            np.savez(str(f)+'.tmp.npz',e=e[j],sector=s,index=j,**r);Path(str(f)+'.tmp.npz').replace(f)
            log(s,j,f'e {e[j]:.6f}  <H> deviation {dev:.1e}')
        del V
    log('max |<H> - e| over new vectors',worst)


def draw(args,d):
    rng=np.random.default_rng(args.seed);return (rng.normal(size=(d,args.tpq))+1j*rng.normal(size=(d,args.tpq)))/np.sqrt(2*d)


def cmd_rest(args):
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True);B=frozen(args);R=draw(args,B.d);n0=np.sum(abs(R)**2,axis=0)
    for s in SECTORS:
        _,V=sector_vectors(args.vectors_dir,args.a,s);C=V.T@R;R-=V@C;del V
        log(s,'projected; removed weight',float(np.sum(abs(C)**2)/n0.sum()))
    for T in args.temperatures:
        f=out/f'rest_s{args.seed}_T{T:g}.npz'
        if f.exists():continue
        recs=[B.stats(B.filter(R[:,i:i+1],1/T),args) for i in range(args.tpq)]
        r={k:np.concatenate([x[k] for x in recs]) for k in recs[0]}
        np.savez(str(f)+'.tmp.npz',T=T,d=B.d,**r);Path(str(f)+'.tmp.npz').replace(f);log('T',T,'done')
    (out/f'rest_s{args.seed}_config.json').write_text(json.dumps(vars(args),indent=1))


def cmd_combine(args):
    out=Path(args.outdir);E=[np.load(f) for f in sorted(out.glob('eig_*.npz'))]
    e=np.array([float(z['e']) for z in E]);obs=np.array([z['obs'][0]/z['norm'][0] for z in E]);st=np.array([z['stopped'][0]/z['norm'][0] for z in E])
    en=np.array([z['energy'][0]/z['norm'][0] for z in E]);rng=np.random.default_rng(3);res=dict(eigenvectors=len(E),temperatures=[],rows=[])
    for T in args.temperatures:
        fs=sorted(out.glob(f'rest_s*_T{T:g}.npz'))
        if not fs:log('no rest vectors at T',T);continue
        R={k:np.concatenate([np.load(f)[k] for f in fs]) for k in ['norm','energy','obs','stopped']};d=float(np.load(fs[0])['d']);m=len(R['norm'])
        w=np.exp(-(e-e.min())/T);shift=np.exp(e.min()/T)       # rest numerators carry exp(-E/T); low weights rescaled by exp(e_min/T)
        reps=[np.arange(m)]+[rng.integers(0,m,m) for _ in range(args.bootstrap)]
        def est(i):
            zl=w.sum();zr=d*R['norm'][i].mean()*shift
            Z=zl+zr;Ebar=(w@en+d*R['energy'][i].mean()*shift)/Z
            O=(w@obs+d*R['obs'][i].mean(0)*shift)/Z;S=(w@st+d*R['stopped'][i].mean(0)*shift)/Z
            return np.r_[zr/Z,Ebar,O,S,np.log(S[1]/S[0])/args.gap]
        v=np.array([est(i) for i in reps]);m0,se=v[0],v[1:].std(0,ddof=1)
        res['rows'].append(dict(T=T,rest_vectors=m,rest_fraction=[m0[0],se[0]],energy=[m0[1],se[1]],obs=m0[2:-3].tolist(),obs_se=se[2:-3].tolist(),
                                stopped=m0[-3:-1].tolist(),beta_op=[m0[-1],se[-1]]))
        log(f'T {T:g}: rest fraction {m0[0]:.4f}({se[0]:.4f})  <E> {m0[1]:.4f}({se[1]:.4f})  beta_op {m0[-1]:.4f}({se[-1]:.4f})  ({m} rest vectors)')
    (out/'hybrid_gibbs.json').write_text(json.dumps(res,indent=1));log('saved',out/'hybrid_gibbs.json')


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);sub=ap.add_subparsers(dest='cmd',required=True)
    for name in ['eigen','rest','combine']:
        p=sub.add_parser(name);p.add_argument('--outdir',required=True);p.add_argument('--temperatures',type=float,nargs='*',default=[])
        p.add_argument('--gap',type=float,default=2.8)
        if name!='combine':
            p.add_argument('--vectors-dir',required=True);p.add_argument('--a',type=float,default=4.);p.add_argument('--size',type=int,default=5)
            p.add_argument('--je',type=float,default=.35);p.add_argument('--jb',type=float,default=2.);p.add_argument('--backend',choices=['gpu','cpu'],default='gpu')
            p.add_argument('--tau',type=float,default=4.);p.add_argument('--coupling',type=float,default=.08)
            p.add_argument('--probe',default='plaquette');p.add_argument('--dt',type=float,default=.04)
            p.add_argument('--tpq',type=int,default=8);p.add_argument('--seed',type=int,default=421)
        else:p.add_argument('--bootstrap',type=int,default=500)
    a=ap.parse_args();dict(eigen=cmd_eigen,rest=cmd_rest,combine=cmd_combine)[a.cmd](a)


if __name__=='__main__':
    main()
