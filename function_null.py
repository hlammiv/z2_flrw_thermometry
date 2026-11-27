"""Adiabatic (level-by-level) null as a function of H(a_end), without diagonalisation.

In the slow limit of a closed system each level keeps the Gibbs weight of the
initial level with the same rank in its own D4 sector (sector_adiabatic.py does
this exactly). Equivalently, per sector s,

    rho_null = sum_s P_s g_s(H_end),   g_s(E) = exp(-E0_s(E)/T0),
    E0_s(E)  = N1_s^-1(N2_s(E)),

where N1_s, N2_s are the sector counting functions (integrated densities of
states) of H(a=1) and H(a_end). Here:
  * N_s come from kernel-polynomial (Chebyshev, Jackson kernel) moments of
    stochastic traces Tr[U_g T_n(H)], combined with D4 characters; the zeroth
    moments are fixed to the exact sector dimensions (fixed-point counts);
  * samples psi = rho^(1/2) r use one Chebyshev recursion on r, accumulate one
    series per sector, then project with P_s (permutations only).
The Hamiltonian acts matrix-free (bit flips by reshape) and the D4 maps are
int32, so memory is a few state vectors plus 8 index maps.

Smoothing the counting functions replaces the exact rank map by a smooth one;
it is exact only in the limit of many moments and probe vectors. Validate
against sector_adiabatic.py on 3x3 and 4x4 before using it at 5x5.

Run (4x4, paired with the exact Lenore null):
  OPENBLAS_NUM_THREADS=1 python3 function_null.py --size 4 --outdir DIR \
      --compare ../results/lenore_20261117/sector_adiabatic_4x4
"""
import argparse,json,platform,sys,time,hashlib
from pathlib import Path
import numpy as np
from sector_adiabatic import ELEMENTS,CLASS,CHARACTERS,SECTORS,site_map
from matrix_free import FreePatch

MULT={'A1':1,'A2':1,'B1':1,'B2':1,'E':2}   # copies of each sector's spectrum


class Lattice(FreePatch):
    """Square FreePatch plus H(a) at any scale factor and the D4 index maps (int32)."""

    def __init__(self,L,je=.35,jb=2.,maps_cache=None):
        """maps_cache: optional directory; the D4 maps depend only on L, so they are
        loaded from maps_L{L}_{g}.npy there when present and saved after building."""
        super().__init__(L,L,je=je,jb=jb);self.L=L
        dt=np.int32 if self.d<2**31 else np.int64;self.maps={}
        cached={g:Path(maps_cache)/f'maps_L{L}_{g}.npy' for g in ELEMENTS} if maps_cache else {}
        if cached and all(f.exists() for f in cached.values()):
            for g,f in cached.items():
                self.maps[g]=np.load(f)
                assert self.maps[g].dtype==dt and len(self.maps[g])==self.d,f
            assert np.array_equal(self.electric[self.maps['r90']],self.electric),'cached maps do not match this lattice'
            return
        idx=np.arange(self.d,dtype=np.int64)
        for g in ELEMENTS:
            img=np.zeros(self.d,dtype=np.int64)
            for q in range(self.n):
                gx,gy=site_map(g,q%L,q//L,L);img|=((idx>>q)&1)<<(gx+L*gy)
            assert np.array_equal(self.electric[img],self.electric),f'{g} is not a symmetry'
            self.maps[g]=img.astype(dt);del img
        del idx
        for g,f in cached.items():
            tmp=f.with_name(f.stem+'.tmp.npy');np.save(tmp,self.maps[g]);tmp.replace(f)

    def apply(self,psi,a):
        if self.backend=='numba':
            from matrix_free import fk
            return fk.h_apply_contig(self.as2d(psi),self.electric,self.jb/a**2,self.n).reshape(psi.shape)
        e=self.electric.reshape((-1,)+(1,)*(psi.ndim-1))
        return e*psi-(self.jb/a**2)*self.field_sum(psi)

    def bounds(self,a,margin=1.01):
        lo,hi=self.electric.min()-self.n*self.jb/a**2,self.electric.max()+self.n*self.jb/a**2
        c,w=(lo+hi)/2,(hi-lo)/2*margin;return c,w

    def act(self,g,v):
        """(U_g v)[g s] = v[s]."""
        out=np.empty_like(v);out[self.maps[g]]=v;return out

    def project(self,s,v):
        chi=CHARACTERS[s];dim=2 if s=='E' else 1
        if self.backend=='numba':
            from matrix_free import fk
            if not hasattr(self,'inv'):   # gather form of act: (U_g v)[i] = v[inv_g[i]]
                self.inv=np.empty((len(ELEMENTS),self.d),dtype=self.maps['e'].dtype)
                for t,g in enumerate(ELEMENTS):self.inv[t,self.maps[g]]=np.arange(self.d,dtype=self.inv.dtype)
            w=np.array([float(chi[CLASS[g]]) for g in ELEMENTS])
            return (fk.project(self.as2d(v),self.inv,w,1.)*dim/8).reshape(v.shape)
        out=np.zeros_like(v)
        for g in ELEMENTS:
            c=chi[CLASS[g]]
            if c:out+=c*self.act(g,v)
        return out*dim/8

    def sector_dims(self):
        """Exact per-copy sector dimensions from fixed-point counts."""
        tr={g:int(np.sum(self.maps[g]==np.arange(self.d,dtype=self.maps[g].dtype))) for g in ELEMENTS}
        return {s:sum(CHARACTERS[s][CLASS[g]]*tr[g] for g in ELEMENTS)*(2 if s=='E' else 1)/8/MULT[s] for s in SECTORS}


def jackson(M):
    n=np.arange(M);q=np.pi/(M+1)
    return ((M-n+1)*np.cos(q*n)+np.sin(q*n)/np.tan(q))/(M+1)


def moments(lat,a,M,probes):
    """Per-copy sector moments mu_s[n] ~ Tr[P_s T_n(Htilde)]/mult, Htilde=(H-c)/w."""
    c,w=lat.bounds(a);R=probes.shape[1]
    rg={g:probes[lat.maps[g]] for g in ELEMENTS}         # <r|U_g t> = sum_s r[g s] t[s]
    tr=np.zeros((len(ELEMENTS),M))
    t0=probes.copy();t1=(lat.apply(t0,a)-c*t0)/w
    for n in range(M):
        if n>=2:t0,t1=t1,2*(lat.apply(t1,a)-c*t1)/w-t0
        t=t0 if n==0 else t1
        for i,g in enumerate(ELEMENTS):tr[i,n]=np.sum(rg[g]*t)/R
    mu={}
    for s in SECTORS:
        chi=np.array([CHARACTERS[s][CLASS[g]] for g in ELEMENTS]);dim=2 if s=='E' else 1
        mu[s]=chi@tr*dim/8/MULT[s]
    return mu,(c,w)


def counting(mu,scale,M,grid,dims=None):
    """Jackson-smoothed counting functions on energies E = c + w cos(theta)."""
    c,w=scale;theta=np.linspace(np.pi,0,grid);E=c+w*np.cos(theta);g=jackson(M);n=np.arange(1,M)
    out={}
    for s,m in mu.items():
        m=m.copy()
        if dims is not None and m[0]!=0:m*=dims[s]/m[0]    # exact zeroth moment
        b=g[1:]*m[1:]/n;N=g[0]*m[0]*(1-theta/np.pi)
        for k in range(0,grid,2048):   # chunked: grid x M would not fit in memory
            N[k:k+2048]-=(2/np.pi)*np.sin(np.outer(theta[k:k+2048],n))@b
        N=np.maximum.accumulate(np.clip(N,0,m[0]))
        out[s]=N
    return E,out


def rank_maps(N1,E1,N2,E2,dims):
    """E0_s(E2): the initial energy with the same per-sector rank."""
    out={}
    for s in SECTORS:
        if not dims[s]:continue
        x=N1[s]+1e-12*np.arange(len(N1[s]))    # strictly increasing for interpolation
        out[s]=np.interp(N2[s],x,E1)
    return out


def chebyshev_coefficients(f,K):
    """Coefficients of f on [-1,1] from K-point Chebyshev-Gauss nodes."""
    from scipy.fft import dct
    th=np.pi*(np.arange(K)+.5)/K;c=dct(f(np.cos(th)),type=2)/K;c[0]/=2
    return c


def row_project(lat,s,v):
    """Projector onto one copy of sector s (for E: the mx = +1 row)."""
    out=lat.project(s,v)
    return (out+lat.act('mx',out))/2 if s=='E' else out


def low_levels(lat,s,a,K,tol=1e-11,maxiter=None,log=None,every=2000):
    """Lowest K levels of one copy of sector s by Lanczos; full-space vectors (both E rows).

    log (optional): called every `every` matrix-vector products with the count, so long runs show
    progress. maxiter caps the ARPACK restarts (scipy raises ArpackNoConvergence when reached)."""
    from scipy.sparse.linalg import LinearOperator,eigsh
    c,w=lat.bounds(a);top=c+w        # P(H-top)P: sector levels negative, complement at 0
    count=[0]
    def mv(x):
        count[0]+=1
        if log and count[0]%every==0:log('matvec',count[0])
        y=row_project(lat,s,x.reshape(-1));return row_project(lat,s,lat.apply(y,a)-top*y)
    e,v=eigsh(LinearOperator((lat.d,lat.d),matvec=mv,dtype=float),k=K,which='SA',tol=tol,maxiter=maxiter,
              v0=row_project(lat,s,np.random.default_rng(1).normal(size=lat.d)))
    if log:log('matvec total',count[0])
    o=np.argsort(e);e,v=e[o]+top,v[:,o]
    vecs=[v]+([lat.act('r90',v)] if s=='E' else [])
    return e,np.hstack(vecs)


class FunctionNull:
    """deflate=K: the lowest K levels of every sector are found by Lanczos at a=1 and a_end
    and paired exactly by rank; KPM counting and the Chebyshev series cover the rest only."""

    def __init__(self,lat,a_end,temperature,M=2000,R=32,grid=40000,order=None,seed=7,probes=None,deflate=0,log=print):
        self.lat,self.a_end,self.T=lat,a_end,temperature;t0=time.perf_counter()
        self.dims=lat.sector_dims();self.K=deflate
        if probes is None:probes=np.random.default_rng(seed).normal(size=(lat.d,R))
        self.low={}
        mus=[]
        for a in [1.,a_end]:
            pr=probes;rest=dict(self.dims)
            if deflate:
                lev={s:low_levels(lat,s,a,min(deflate,int(self.dims[s])-1)) for s in SECTORS if self.dims[s]>1}
                Q=np.hstack([v for _,v in lev.values()]);pr=probes-Q@(Q.T@probes)
                rest={s:self.dims[s]-(len(lev[s][0]) if s in lev else 0) for s in SECTORS}
                self.low[a]={s:(e,v if a==a_end else None) for s,(e,v) in lev.items()};del Q
                log(f'lanczos a={a}',round(time.perf_counter()-t0),'s')
            mu,sc=moments(lat,a,M,pr);mus.append((mu,sc,rest));log(f'moments a={a}',round(time.perf_counter()-t0),'s')
        (mu1,sc1,r1),(mu2,sc2,r2)=mus
        self.mu=(mu1,mu2);E1,N1=counting(mu1,sc1,M,grid,r1);E2,N2=counting(mu2,sc2,M,grid,r2)
        self.E1,self.N1,self.E2,self.N2=E1,N1,E2,N2;self.scale=sc2
        self.E0=rank_maps(N1,E1,N2,E2,{s:r1[s] for s in SECTORS})
        self.eref=min(v.min() for v in self.E0.values())
        if deflate:self.eref=min(self.eref,min(e.min() for e,_ in self.low[1.].values()))
        # Below the last exact level the rest has no weight; clamp so the series stays smooth.
        self.floor={s:(self.low[a_end][s][0][-1] if deflate and s in self.low[a_end] else -np.inf) for s in SECTORS}
        K=order or M;c,w=sc2;self.coef={};self.fit_error={}
        for s,e0 in self.E0.items():
            h=lambda x,s=s,e0=e0:np.exp(-(np.interp(np.maximum(c+w*x,self.floor[s]),E2,e0)-self.eref)/(2*self.T))
            self.coef[s]=chebyshev_coefficients(h,K)
            xs=np.cos(np.linspace(0,np.pi,4001));fit=np.polynomial.chebyshev.chebval(xs,self.coef[s])
            self.fit_error[s]=float(np.max(abs(fit-h(xs)))/np.max(h(xs)))
        log('coefficients',{s:f'{v:.1e}' for s,v in self.fit_error.items()})

    def g(self,s,E):
        """Model weight per level of the smooth part (unnormalised): exp(-(E0_s(E)-eref)/T)."""
        return np.exp(-(np.interp(np.maximum(E,self.floor[s]),self.E2,self.E0[s])-self.eref)/self.T)

    def low_weights(self,s):
        """Exact weights of the deflated levels at a_end (per copy, same rank as at a=1)."""
        return np.exp(-(self.low[1.][s][0]-self.eref)/self.T)

    def sqrt_apply(self,r):
        """sum_s P_s g_s(H_end)^(1/2) r (+ exact low levels when deflated)."""
        lat,a=self.lat,self.a_end;c,w=self.scale;K=len(next(iter(self.coef.values())))
        out=np.zeros_like(r)
        if self.K:
            for s,(e,v) in self.low[a].items():
                sq=np.sqrt(np.tile(self.low_weights(s),v.shape[1]//len(e)))[:,None]
                ov=v.T@r;out+=v@(sq*ov);r=r-v@ov
        acc={s:self.coef[s][0]*r for s in self.coef}
        t0=r;t1=(lat.apply(r,a)-c*r)/w
        for k in range(1,K):
            if k>=2:t0,t1=t1,2*(lat.apply(t1,a)-c*t1)/w-t0
            for s in acc:acc[s]+=self.coef[s][k]*t1
        return out+sum(lat.project(s,acc[s]) for s in acc)


def gaussian(d,count,rng):
    """Same draw as sector_adiabatic.sample (common random numbers)."""
    return (rng.normal(size=(d,count))+1j*rng.normal(size=(d,count)))/np.sqrt(2*d)


def parser():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--size',type=int,default=4);ap.add_argument('--vectors',type=int,default=128)
    ap.add_argument('--batch',type=int,default=4);ap.add_argument('--seed',type=int,default=20261121)
    ap.add_argument('--moments',type=int,default=2000);ap.add_argument('--probes',type=int,default=32)
    ap.add_argument('--order',type=int,default=None);ap.add_argument('--probe-seed',type=int,default=7)
    ap.add_argument('--grid',type=int,default=40000);ap.add_argument('--deflate',type=int,default=0,help='exact Lanczos levels per sector')
    ap.add_argument('--temperature',type=float,default=1.8);ap.add_argument('--je',type=float,default=.35)
    ap.add_argument('--jb',type=float,default=2.);ap.add_argument('--a-end',type=float,default=2.)
    ap.add_argument('--compare',default=None,help='sector_adiabatic output dir (same --seed/--batch) for paired checks')
    ap.add_argument('--outdir',required=True)
    return ap


def run(args):
    from history_tpq import observables,expectations,write_json
    from large_thermal import clean
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True);t0=time.perf_counter()
    src={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest() for f in ['function_null.py','sector_adiabatic.py','matrix_free.py']}
    write_json(out/'config.json',dict(config={k:v for k,v in vars(args).items() if k!='outdir'},source_sha256=src,
        command=sys.argv,python=sys.version,numpy=np.__version__,host=platform.node()))
    lat=Lattice(args.size,args.je,args.jb)
    fn=FunctionNull(lat,args.a_end,args.temperature,args.moments,args.probes,args.grid,args.order,args.probe_seed,
                    deflate=args.deflate,log=lambda *x:print(*x,flush=True))
    p=lat   # FreePatch interface: observables and pauli without index tables
    obs=observables(p);rng=np.random.default_rng(args.seed);rec=dict(norm=[],obs=[],energy=[])
    for k in range(0,args.vectors,args.batch):
        psi=fn.sqrt_apply(gaussian(p.d,min(args.batch,args.vectors-k),rng))
        rec['norm'].append(np.sum(abs(psi)**2,axis=0));rec['obs'].append(expectations(p,psi,obs))
        rec['energy'].append(np.sum(psi.conj()*lat.apply(psi,args.a_end),axis=0).real)
        print('batch',k//args.batch,round(time.perf_counter()-t0),'s',flush=True)
    rec={k:np.concatenate(v) for k,v in rec.items()};np.savez(out/'function_records.npz',**rec)
    names=[o[0] for o in obs];n=len(rec['norm']);boot=np.random.default_rng(args.seed+1)
    reps=[np.arange(n)]+[boot.integers(0,n,n) for _ in range(1000)]
    stat=lambda f:(lambda v:dict(estimate=v[0].tolist(),standard_error=v[1:].std(0,ddof=1).tolist()))(np.array([f(i) for i in reps]))
    res=dict(config=vars(args),sector_dims=fn.dims,deflated_levels={s:len(e) for s,(e,_) in fn.low.get(args.a_end,{}).items()},chebyshev_fit_error=fn.fit_error,vectors=n,names=names,
             observables=stat(lambda i:rec['obs'][i].sum(0)/rec['norm'][i].sum()),
             energy=stat(lambda i:rec['energy'][i].sum()/rec['norm'][i].sum()))
    if args.compare:
        cmp=Path(args.compare);ex=json.loads((cmp/'sector_adiabatic.json').read_text());xr=dict(np.load(cmp/'adiabatic_records.npz'))
        xc=json.loads((cmp/'config.json').read_text())['config'];m=min(n,len(xr['norm']))
        same=['size','seed','batch','temperature','je','jb','a_end']
        if any(xc[k]!=vars(args)[k] for k in same):raise SystemExit(f'comparison run differs in {same}')
        def diff(i):
            return np.concatenate([rec['obs'][i].sum(0)/rec['norm'][i].sum()-xr['obs'][i].sum(0)/xr['norm'][i].sum(),
                                   [rec['energy'][i].sum()/rec['norm'][i].sum()-xr['energy'][i].sum()/xr['norm'][i].sum()]])
        preps=[np.arange(m)]+[boot.integers(0,m,m) for _ in range(1000)]
        v=np.array([diff(i) for i in preps])
        res['exact']=dict(observables=ex['exact']['estimate'],energy=ex['exact']['energy'])
        res['paired_minus_exact_sampler']=dict(names=names+['energy'],estimate=v[0].tolist(),standard_error=v[1:].std(0,ddof=1).tolist(),vectors=m)
    res['wall_seconds']=time.perf_counter()-t0
    res['caveats']=['Smoothed (KPM, Jackson) rank map; exact only as moments and probes grow.',
                    'Paired comparison uses the same Gaussian vectors as sector_adiabatic (same --seed, --batch).']
    write_json(out/'function_null.json',clean(res));print('saved',out/'function_null.json',flush=True)
    return res


if __name__=='__main__':
    run(parser().parse_args())
