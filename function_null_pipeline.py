"""Function-based adiabatic null split into independent jobs (for 5x5 on Lenore).

Same estimator as function_null.FunctionNull (deflated KPM rank map, Chebyshev
rho^(1/2)), restructured so no job holds more than a few state vectors:

  moments   one probe block (seed, R probes) at one scale factor: per-probe traces
            <r|U_g T_n(H~)|r> for one element per D4 class; checkpointed, resumable.
  lanczos   lowest K levels of one sector at one scale factor; saves eigenvalues and
            the overlaps of every level vector with every probe block; at a_end also
            the vectors (float64 .npy, ~0.27 GB each at 5x5) for sampling.
  combine   deflated sector moments r^T (1-Q) P_s T_n r = r^T P_s T_n r
            - sum_{u in s} (u.r)^2 T_n(e_u) (exact algebra, no vectors needed),
            counting functions, rank maps, Chebyshev coefficients -> model.npz.
  sample    psi = sum_s P_s h_s(H) r + sum_u (sqrt(p_u) - h_s(e_u)) u (u.r): records
            norm, observables, energy and (optionally) the stopped-protocol detector,
            one npz per batch (resumable).
  summarize bootstrap estimates; optional paired comparison with sector_adiabatic.

Layout: all jobs share --outdir. Run from research/, e.g.
  python3 function_null_pipeline.py moments --size 5 --a 1 --seed 101 --probes 2 --outdir D
  python3 function_null_pipeline.py lanczos --size 5 --a 2 --sector E --levels 20 --probe-seeds 101 102 --probes 2 --save-vectors --outdir D
  python3 function_null_pipeline.py combine --outdir D --a-end 2
  python3 function_null_pipeline.py sample --outdir D --seed 7 --vectors 2 --batch 1 --detector
  python3 function_null_pipeline.py summarize --outdir D [--compare ../results/lenore_20261117/sector_adiabatic_4x4]
"""
import argparse,json,os,platform,sys,time,hashlib
from pathlib import Path
import numpy as np
from function_null import (Lattice,row_project,SECTORS,MULT,CHARACTERS,CLASS,counting,rank_maps,
                           chebyshev_coefficients,low_levels,gaussian)

REPS=[('e',1),('r180',1),('r90',2),('mx',2),('md',2)]   # one element per D4 class, class size
T0=time.perf_counter()


def log(*x):print(f'[{time.perf_counter()-T0:8.0f} s]',*x,flush=True)


def atomic_savez(path,**data):
    tmp=Path(str(path)+'.tmp.npz');np.savez(tmp,**data);os.replace(tmp,path)


def probes(d,seed,R):
    return np.random.default_rng(seed).normal(size=(d,R))


def tag(a):return f'{a:g}'


def manifest(out,args,name):
    src={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest()
         for f in ['function_null_pipeline.py','function_null.py','matrix_free.py','sector_adiabatic.py']}
    p=Path(out)/f'manifest_{name}.json'
    p.write_text(json.dumps(dict(config=vars(args),source_sha256=src,command=sys.argv,python=sys.version,
                                 numpy=np.__version__,host=platform.node(),started=time.ctime()),indent=1))


# ---------------------------------------------------------------- moments
def spectral_bounds(out,lat,a_val,margin=.01):
    """Chebyshev scale (centre, half-width) from Lanczos extremes of H(a), 1% margin; cached."""
    f=Path(out)/f'bounds_a{tag(a_val)}.json'
    if not f.exists():
        from scipy.sparse.linalg import LinearOperator,eigsh
        op=LinearOperator((lat.d,lat.d),matvec=lambda x:lat.apply(x.reshape(-1),a_val),dtype=float)
        v0=np.random.default_rng(0).normal(size=lat.d)
        lo=float(eigsh(op,k=1,which='SA',tol=1e-8,v0=v0,return_eigenvectors=False)[0])
        hi=float(eigsh(op,k=1,which='LA',tol=1e-8,v0=v0,return_eigenvectors=False)[0])
        tmp=Path(str(f)+'.tmp');tmp.write_text(json.dumps(dict(lowest=lo,highest=hi,margin=margin)));os.replace(tmp,f)
        log('bounds',a_val,lo,hi)
    b=json.loads(f.read_text());lo,hi=b['lowest'],b['highest'];pad=b['margin']*(hi-lo)
    return (lo+hi)/2,(hi-lo)/2+pad


def cmd_moments(a):
    out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    f=out/f'moments_a{tag(a.a)}_s{a.seed}.npz'
    if f.exists():log('exists',f);return
    manifest(out,a,f'moments_a{tag(a.a)}_s{a.seed}')
    lat=Lattice(a.size,a.je,a.jb,maps_cache=out);c,w=(spectral_bounds(out,lat,a.a) if a.bounds=='lanczos' else lat.bounds(a.a))
    pr=probes(lat.d,a.seed,a.probes)
    rg={g:(pr if g=='e' else pr[lat.maps[g]]) for g,_ in REPS};del lat.maps   # maps no longer needed
    if getattr(a,'gpu',False):
        tr=moments_gpu(lat,a.a,c,w,pr,rg,a.moments)
        atomic_savez(f,tr=tr,a=a.a,seed=a.seed,scale=np.array([c,w]),moments=a.moments,backend='gpu');log('saved',f);return
    ck=out/f'moments_a{tag(a.a)}_s{a.seed}.ckpt.npz'
    if ck.exists():
        z=np.load(ck);tr=z['tr'];start=int(z['n']);t0,t1=z['t0'],z['t1'];log('resume at',start)
    else:
        tr=np.zeros((a.probes,len(REPS),a.moments));start=0;t0=pr.copy();t1=(lat.apply(t0,a.a)-c*t0)/w
    for n in range(start,a.moments):
        if n>=2:t0,t1=t1,2*(lat.apply(t1,a.a)-c*t1)/w-t0
        t=t0 if n==0 else t1
        for i,(g,_) in enumerate(REPS):tr[:,i,n]=np.einsum('ij,ij->j',rg[g],t)
        if (n+1)%a.checkpoint==0 and n+1<a.moments:
            atomic_savez(ck,tr=tr,n=n+1,t0=t0,t1=t1);log('moment',n+1)
    atomic_savez(f,tr=tr,a=a.a,seed=a.seed,scale=np.array([c,w]),moments=a.moments)
    if ck.exists():ck.unlink()
    log('saved',f)


def moments_gpu(lat,a_val,c,w,pr,rg,M):
    """Same traces as the CPU loop, one probe column at a time on the device."""
    import cupy as cp,gpu_backend as gb
    g=gb.GpuPatch(lat.nx,lat.ny,je=lat.je,jb=lat.jb);coef=lat.jb/a_val**2
    tr=np.zeros((pr.shape[1],len(REPS),M))
    for j in range(pr.shape[1]):
        R=[cp.asarray(np.ascontiguousarray(rg[gname][:,j])) for gname,_ in REPS]
        t0=cp.asarray(np.ascontiguousarray(pr[:,j]));t1=(g.h_apply(t0,coef)-c*t0)/w
        for n in range(M):
            if n>=2:g.cheb_step(t1,t0,coef,c,w);t0,t1=t1,t0
            t=t0 if n==0 else t1
            for i,v in enumerate(R):tr[j,i,n]=float(cp.dot(v,t))
            if (n+1)%200==0:log('gpu moment',n+1,'column',j)
        del R,t0,t1;cp.get_default_memory_pool().free_all_blocks()
    return tr


# ---------------------------------------------------------------- lanczos
def cmd_lanczos(a):
    out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    f=out/f'lanczos_a{tag(a.a)}_{a.sector}.npz'
    if f.exists():log('exists',f);return
    manifest(out,a,f'lanczos_a{tag(a.a)}_{a.sector}')
    lat=Lattice(a.size,a.je,a.jb,maps_cache=out)
    e,v=low_levels(lat,a.sector,a.a,a.levels,tol=getattr(a,'tol',1e-11),maxiter=getattr(a,'maxiter',None),log=log)
    log('levels',e[:3],'...',e[-1])
    res=max(float(np.linalg.norm(row_project(lat,a.sector,lat.apply(v[:,i],a.a))-e[i]*v[:,i])) for i in range(len(e)))   # one vector at a time
    log('max residual |Hv - ev|',res)
    ov={str(s):v.T@probes(lat.d,s,a.probes) for s in a.probe_seeds}
    if a.save_vectors:
        vf=out/f'vectors_a{tag(a.a)}_{a.sector}.npy';tmp=Path(str(vf)+'.tmp.npy');np.save(tmp,v);os.replace(tmp,vf)
    atomic_savez(f,e=e,sector=a.sector,a=a.a,nvec=v.shape[1],probe_seeds=np.array(a.probe_seeds),**{f'ov_{k}':x for k,x in ov.items()})
    log('saved',f)


# ---------------------------------------------------------------- combine
def chebT(n,x):
    """T_k(x) for k < n, x in [-1,1] (array over x)."""
    return np.cos(np.outer(np.arange(n),np.arccos(np.clip(x,-1,1))))


def sector_moments(out,a_val,lat_dims,low,M_use=None,seeds=None):
    files=sorted(out.glob(f'moments_a{tag(a_val)}_s*.npz'));files=[x for x in files if '.ckpt' not in x.name]
    if seeds:files=[x for x in files if int(x.stem.split('_s')[-1]) in seeds]
    if not files:raise SystemExit(f'no moments for a={a_val}')
    zs=[np.load(x) for x in files];M=min(int(z['moments']) for z in zs) if M_use is None else M_use
    scale=zs[0]['scale'];c,w=scale;mu={s:[] for s in SECTORS};used=[]
    for z in zs:
        if not np.allclose(z['scale'],scale):raise SystemExit('moment files use different scales')
        seed=str(int(z['seed']));tr=z['tr'][:,:,:M];used.append(seed)
        for s in SECTORS:
            chi=np.array([CHARACTERS[s][CLASS[g]]*size for g,size in REPS]);dim=2 if s=='E' else 1
            m=np.einsum('c,jcn->jn',chi,tr)*dim/8/MULT[s]
            if s in low:
                e,ovs=low[s];ov=ovs[seed]                       # (nvec, R)
                Tn=chebT(M,(e-c)/w);reps=ov.shape[0]//len(e)    # E: both rows share eigenvalues
                m=m-np.einsum('uj,nu->jn',ov**2,np.tile(Tn,(1,reps)))/MULT[s]
            mu[s].append(m)
    mu={s:np.concatenate(v).mean(0) for s,v in mu.items()}
    rest={s:lat_dims[s]-(len(low[s][0]) if s in low else 0) for s in SECTORS}
    return mu,(c,w),rest,M,used


def cmd_combine(a):
    out=Path(a.outdir);cfg=json.loads(next(out.glob('manifest_moments_*.json')).read_text())['config']
    dims=sector_dims(out,cfg)
    lows={}
    for av in [1.,a.a_end]:
        lows[av]={}
        for s in SECTORS:
            f=out/f'lanczos_a{tag(av)}_{s}.npz'
            if f.exists():
                z=np.load(f);lows[av][s]=(z['e'],{k[3:]:z[k] for k in z.files if k.startswith('ov_')})
    if set(lows[1.])!=set(lows[a.a_end]):raise SystemExit('lanczos files missing for some sectors')
    for s in lows[1.]:
        if len(lows[1.][s][0])!=len(lows[a.a_end][s][0]):raise SystemExit(f'{s}: different K at the two scale factors')
    mu1,sc1,r1,M1,u1=sector_moments(out,1.,dims,lows[1.],a.moments_use,seeds=a.probe_seeds);mu2,sc2,r2,M2,u2=sector_moments(out,a.a_end,dims,lows[a.a_end],M1,seeds=a.probe_seeds)
    model_dir=Path(a.model_dir or out);model_dir.mkdir(parents=True,exist_ok=True)
    if sorted(u1)!=sorted(u2):raise SystemExit(f'probe seeds differ between scale factors: {u1} vs {u2}')
    E1,N1=counting(mu1,sc1,M1,a.grid,r1);E2,N2=counting(mu2,sc2,M1,a.grid,r2)
    E0=rank_maps(N1,E1,N2,E2,r1);eref=min(v.min() for v in E0.values())
    if lows[1.]:eref=min(eref,min(e.min() for e,_ in lows[1.].values()))
    # Clamp the series below the middle deflated level: its kink then rings only onto deflated
    # levels, whose weights sample() corrects exactly, not onto the first undeflated ones.
    floor={s:(lows[a.a_end][s][0][len(lows[a.a_end][s][0])//2] if s in lows[a.a_end] else -np.inf) for s in SECTORS}
    c,w=sc2;K=a.order or M1;coef={};fit={}
    for s,e0 in E0.items():
        h=lambda x,s=s,e0=e0:np.exp(-(np.interp(np.maximum(c+w*x,floor[s]),E2,e0)-eref)/(2*a.temperature))
        cf=chebyshev_coefficients(h,K)
        big=np.flatnonzero(abs(cf)>a.tolerance*abs(cf).max());cf=cf[:big[-1]+1]
        xs=np.cos(np.linspace(0,np.pi,4001));fit[s]=float(np.max(abs(np.polynomial.chebyshev.chebval(xs,cf)-h(xs)))/np.max(h(xs)))
        coef[s]=cf
    order=max(len(v) for v in coef.values());coef={s:np.pad(v,(0,order-len(v))) for s,v in coef.items()}
    data=dict(a_end=a.a_end,temperature=a.temperature,scale=np.array(sc2),eref=eref,E2=E2,order=order,
              sectors=np.array(list(E0)),moments=M1,probe_seeds=np.array(sorted(u1)))
    for s in E0:
        data[f'coef_{s}']=coef[s];data[f'E0_{s}']=E0[s];data[f'floor_{s}']=floor[s]
        if s in lows[1.]:data[f'e1_{s}']=lows[1.][s][0];data[f'e2_{s}']=lows[a.a_end][s][0]
    atomic_savez(model_dir/'model.npz',**data)
    info=dict(size=cfg['size'],moments=M1,probes=len(u1)*cfg['probes'],probe_seeds=sorted(u1),deflated={s:len(lows[1.][s][0]) for s in lows[1.]},
              chebyshev_order=order,fit_error=fit,sector_dims=dims)
    (model_dir/'model.json').write_text(json.dumps(info,indent=1));log('saved model',info)


def sector_dims(out,cfg):
    """Exact per-copy sector dimensions (cached in the run directory: 100 s at 5x5)."""
    f=Path(out)/'sector_dims.json'
    if not f.exists():f.write_text(json.dumps(Lattice(cfg['size'],cfg['je'],cfg['jb'],maps_cache=out).sector_dims()))
    return json.loads(f.read_text())


# ---------------------------------------------------------------- sample
class Model:
    def __init__(self,out):
        z=np.load(Path(out)/'model.npz');self.z=z
        self.sectors=[str(s) for s in z['sectors']];self.c,self.w=z['scale'];self.T=float(z['temperature'])
        self.eref=float(z['eref']);self.a_end=float(z['a_end'])
        self.coef={s:z[f'coef_{s}'] for s in self.sectors}
        self.low={s:(z[f'e1_{s}'],z[f'e2_{s}']) for s in self.sectors if f'e1_{s}' in z.files}

    def h_cheb(self,s,E):
        return np.polynomial.chebyshev.chebval((np.asarray(E)-self.c)/self.w,self.coef[s])

    def sqrt_apply(self,lat,r,vectors):
        """sum_s P_s h_s(H) r + sum_u (sqrt p_u - h_s(e_u)) u (u.r)."""
        c,w,a=self.c,self.w,self.a_end;K=len(next(iter(self.coef.values())))
        out=np.zeros_like(r)
        for s,(e1,e2) in self.low.items():
            v=np.load(vectors[s],mmap_mode='r');reps=v.shape[1]//len(e1)
            fac=np.tile(np.exp(-(e1-self.eref)/(2*self.T))-self.h_cheb(s,e2),reps)
            for j in range(v.shape[1]):     # one vector at a time from disk
                u=np.asarray(v[:,j]);out+=np.outer(u,fac[j]*(u@r)) if r.ndim==2 else fac[j]*(u@r)*u
            del v
        acc={s:self.coef[s][0]*r for s in self.coef}
        t0=r;t1=(lat.apply(r,a)-c*r)/w
        for k in range(1,K):
            if k>=2:t0,t1=t1,2*(lat.apply(t1,a)-c*t1)/w-t0
            for s in acc:acc[s]+=self.coef[s][k]*t1
            if k%200==0:log('chebyshev',k,'/',K)
        del t0,t1
        for s in list(acc):out+=lat.project(s,acc.pop(s))
        return out

    def sqrt_apply_gpu(self,lat,g,r,vectors):
        """As sqrt_apply, with P_s applied to r first (it commutes with H) and each sector's
        Chebyshev series on the device; r is (d, B) NumPy, the result NumPy."""
        import cupy as cp
        c,w,a=self.c,self.w,self.a_end;coef=lat.jb/a**2;out=np.zeros_like(r)
        for s,(e1,e2) in self.low.items():
            v=np.load(vectors[s],mmap_mode='r');reps=v.shape[1]//len(e1)
            fac=np.tile(np.exp(-(e1-self.eref)/(2*self.T))-self.h_cheb(s,e2),reps)
            for j in range(v.shape[1]):
                u=np.asarray(v[:,j]);out+=np.outer(u,fac[j]*(u@r))
            del v
        for s,cf in self.coef.items():
            t0=cp.asarray(np.ascontiguousarray(lat.project(s,r)));t1=(g.h_apply(t0,coef)-c*t0)/w
            acc=cf[0]*t0+cf[1]*t1
            for k in range(2,len(cf)):
                g.cheb_step(t1,t0,coef,c,w);t0,t1=t1,t0;acc+=cf[k]*t1
            out+=acc.get();del t0,t1,acc;cp.get_default_memory_pool().free_all_blocks();log('gpu sector',s)
        return out


def cmd_sample(a):
    from history_tpq import observables,expectations,detector
    from matrix_free import FreePatch
    out=Path(a.outdir);m=Model(a.model_dir or out);cfg=json.loads(next(out.glob('manifest_moments_*.json')).read_text())['config']
    sd=Path(a.model_dir or out)/f'samples_s{a.seed}';sd.mkdir(exist_ok=True);manifest(sd,a,'sample')
    lat=Lattice(cfg['size'],cfg['je'],cfg['jb'],maps_cache=out);obs=observables(lat)
    vectors={s:out/f'vectors_a{tag(m.a_end)}_{s}.npy' for s in m.low}
    frozen=FreePatch(lat.nx,lat.ny,je=lat.je,jb=lat.jb/m.a_end**2) if a.detector else None
    probe=next(x for x in lat.probes if x[0]==a.probe) if a.detector else None
    rng=np.random.default_rng(a.seed)
    for b,k in enumerate(range(0,a.vectors,a.batch)):
        r=gaussian(lat.d,min(a.batch,a.vectors-k),rng)      # same draw sequence as sector_adiabatic
        f=sd/f'batch_{b:04d}.npz'
        if f.exists():continue
        if getattr(a,'gpu',False):
            import gpu_backend as gb
            if b==0 or 'gp' not in locals():gp=gb.GpuPatch(lat.nx,lat.ny,je=lat.je,jb=lat.jb);gf=gp.with_jb(lat.jb/m.a_end**2)
            psi=m.sqrt_apply_gpu(lat,gp,r,vectors);dpsi=gb.cp.asarray(psi)
            rec=dict(norm=np.sum(abs(psi)**2,axis=0),obs=gp.expect(dpsi,obs),energy=gf.energy(dpsi,gf.jb));del dpsi
            if a.detector:rec['stopped']=np.array(gb.detector(gf,psi,0.,a.tau,0.,1.5,a.dt,a.gap,a.coupling,probe)).T
        else:
            psi=m.sqrt_apply(lat,r,vectors);rec=dict(norm=np.sum(abs(psi)**2,axis=0),obs=expectations(lat,psi,obs),
                     energy=np.sum(psi.conj()*lat.apply(psi,m.a_end),axis=0).real)
            if a.detector:
                rec['stopped']=np.array(detector(frozen,psi,0.,a.tau,0.,1.5,a.dt,a.gap,a.coupling,probe)).T
        atomic_savez(f,**rec,names=np.array([o[0] for o in obs]));log('batch',b)


# ---------------------------------------------------------------- summarize
def cmd_summarize(a):
    out=Path(a.model_dir or a.outdir);files=sorted(out.glob(f'samples_s*/batch_*.npz'))
    groups={}
    for f in files:groups.setdefault(f.parent.name,[]).append(f)
    recs=[]
    for g in sorted(groups):
        zs=[np.load(f) for f in sorted(groups[g])];recs.append({k:np.concatenate([z[k] for z in zs]) for k in zs[0].files if k!='names'})
        names=[str(x) for x in zs[0]['names']]
    rec={k:np.concatenate([r[k] for r in recs]) for k in recs[0]}
    n=len(rec['norm']);boot=np.random.default_rng(1);reps=[np.arange(n)]+[boot.integers(0,n,n) for _ in range(1000)]
    def stat(fn):
        v=np.array([fn(i) for i in reps]);return dict(estimate=v[0].tolist(),standard_error=v[1:].std(0,ddof=1).tolist())
    res=dict(model=json.loads((out/'model.json').read_text()),vectors=n,names=names,
             observables=stat(lambda i:rec['obs'][i].sum(0)/rec['norm'][i].sum()),
             energy=stat(lambda i:rec['energy'][i].sum()/rec['norm'][i].sum()))
    if 'stopped' in rec:
        cfg=json.loads(next(out.glob('samples_s*/manifest_sample.json')).read_text())['config'];lam2=cfg['coupling']**2
        def det(i):
            up,down=rec['stopped'][i].sum(0)/rec['norm'][i].sum()/lam2;return [up,down,np.log(down/up)/cfg['gap']]
        res['detector']=dict(names=['P_up_per_coupling2','P_down_per_coupling2','beta_operational'],**stat(det))
    if a.compare:
        cmp=Path(a.compare);ex=json.loads((cmp/'sector_adiabatic.json').read_text());xr=dict(np.load(cmp/'adiabatic_records.npz'))
        mm=min(n,len(xr['norm']));preps=[np.arange(mm)]+[boot.integers(0,mm,mm) for _ in range(1000)]
        def diff(i):
            return np.r_[rec['obs'][i].sum(0)/rec['norm'][i].sum()-xr['obs'][i].sum(0)/xr['norm'][i].sum(),
                         rec['energy'][i].sum()/rec['norm'][i].sum()-xr['energy'][i].sum()/xr['norm'][i].sum()]
        v=np.array([diff(i) for i in preps])
        res['exact']=dict(observables=ex['exact']['estimate'],energy=ex['exact']['energy'])
        res['paired_minus_exact_sampler']=dict(names=names+['energy'],estimate=v[0].tolist(),standard_error=v[1:].std(0,ddof=1).tolist(),vectors=mm)
    from large_thermal import clean
    (out/'function_null.json').write_text(json.dumps(clean(res),indent=1));log('saved',out/'function_null.json')
    return res


def parser():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);sub=ap.add_subparsers(dest='cmd',required=True)
    def common(p,physics=True):
        p.add_argument('--outdir',required=True)
        if physics:
            p.add_argument('--size',type=int,default=5);p.add_argument('--je',type=float,default=.35);p.add_argument('--jb',type=float,default=2.)
    p=sub.add_parser('moments');common(p);p.add_argument('--a',type=float,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--probes',type=int,default=2);p.add_argument('--moments',type=int,default=2000);p.add_argument('--checkpoint',type=int,default=200)
    p.add_argument('--bounds',default='lanczos',choices=['lanczos','gershgorin']);p.add_argument('--gpu',action='store_true')
    p=sub.add_parser('lanczos');common(p);p.add_argument('--a',type=float,required=True);p.add_argument('--sector',required=True,choices=SECTORS)
    p.add_argument('--levels',type=int,default=20);p.add_argument('--probe-seeds',type=int,nargs='+',required=True)
    p.add_argument('--probes',type=int,default=2);p.add_argument('--save-vectors',action='store_true')
    p.add_argument('--tol',type=float,default=1e-11,help='ARPACK relative tolerance');p.add_argument('--maxiter',type=int,default=None,help='ARPACK restart cap')
    p=sub.add_parser('combine');common(p,False);p.add_argument('--a-end',type=float,default=2.);p.add_argument('--temperature',type=float,default=1.8)
    p.add_argument('--grid',type=int,default=40000);p.add_argument('--order',type=int,default=None);p.add_argument('--tolerance',type=float,default=1e-10)
    p.add_argument('--probe-seeds',type=int,nargs='+',default=None,help='use only these moment files')
    p.add_argument('--moments-use',type=int,default=None,help='use only the first N moments (default: all)');p.add_argument('--model-dir',default=None,help='write model here (default --outdir)')
    p=sub.add_parser('sample');common(p,False);p.add_argument('--model-dir',default=None);p.add_argument('--seed',type=int,required=True);p.add_argument('--vectors',type=int,default=2)
    p.add_argument('--batch',type=int,default=1);p.add_argument('--detector',action='store_true');p.add_argument('--gpu',action='store_true')
    p.add_argument('--tau',type=float,default=4.);p.add_argument('--gap',type=float,default=2.8);p.add_argument('--coupling',type=float,default=.08)
    p.add_argument('--probe',default='plaquette');p.add_argument('--dt',type=float,default=.04)
    p=sub.add_parser('summarize');common(p,False);p.add_argument('--model-dir',default=None);p.add_argument('--compare',default=None)
    return ap


if __name__=='__main__':
    a=parser().parse_args();dict(moments=cmd_moments,lanczos=cmd_lanczos,combine=cmd_combine,sample=cmd_sample,summarize=cmd_summarize)[a.cmd](a)
