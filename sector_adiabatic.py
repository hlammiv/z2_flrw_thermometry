"""Symmetry-resolved adiabatic (level-by-level) null for the square Z2 patch.

H(a) on an open L x L plaquette grid commutes with the D4 symmetry of the square
(plaquette permutations; the boundary electric terms respect it). Levels in
different D4 sectors can cross as a changes, so the slow-ramp limit of a closed
system carries each initial Gibbs weight to the level of the *same rank within
its own sector*, not of the same global rank. This module builds real
orthonormal sector bases (A1, A2, B1, B2, and one row of E selected by the
x-reflection; the other E row is its image under the 90-degree rotation),
diagonalises H(a) per sector, and returns the adiabatic state's exact
observables, energy and sampled detector vectors.

evolving_null.Model.adiabatic uses global rank; `compare_global` measures the
difference on small lattices.

Run (4x4 needs ~5 GB for the E sector):
  OPENBLAS_NUM_THREADS=1 python3 sector_adiabatic.py --size 4 --vectors 64 --outdir DIR
"""
import argparse,json,platform,sys,time,hashlib
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from square_probe import Patch
from large_thermal import clean
from history_tpq import observables,expectations,detector,write_json

# D4 classes: e, C2, C4 (2), sigma_axis (2), sigma_diag (2). Element order below.
ELEMENTS=['e','r90','r180','r270','mx','my','md','ma']
CLASS={'e':0,'r180':1,'r90':2,'r270':2,'mx':3,'my':3,'md':4,'ma':4}
CHARACTERS={'A1':[1,1,1,1,1],'A2':[1,1,1,-1,-1],'B1':[1,1,-1,1,-1],'B2':[1,1,-1,-1,1],'E':[2,-2,0,0,0]}
SECTORS=['A1','A2','B1','B2','E']   # 'E' means the mx = +1 row of E; multiplicity 2


def site_map(g,x,y,L):
    m=L-1
    return {'e':(x,y),'r90':(m-y,x),'r180':(m-x,m-y),'r270':(y,m-x),
            'mx':(m-x,y),'my':(x,m-y),'md':(y,x),'ma':(m-y,m-x)}[g]


def state_maps(p):
    """Index permutation for every group element: (U_g psi)[g s] = psi[s]."""
    L=p.nx;assert p.nx==p.ny,'D4 needs a square patch'
    out={}
    for g in ELEMENTS:
        img=np.zeros(p.d,dtype=np.int64)
        for q in range(p.n):
            x,y=q%L,q//L;gx,gy=site_map(g,x,y,L);img|=((p.index>>q)&1)<<(gx+L*gy)
        assert np.array_equal(p.electric[img],p.electric),f'{g} is not a symmetry'
        out[g]=img
    return out


def sector_bases(p,maps):
    """Sparse real orthonormal basis (d x d_s) for each sector."""
    reps=np.min(np.stack([maps[g] for g in ELEMENTS]),axis=0)
    order=np.argsort(reps,kind='stable');bounds=np.flatnonzero(np.diff(reps[order]))+1
    cols={s:([],[],[]) for s in SECTORS};count={s:0 for s in SECTORS}
    for members in np.split(order,bounds):
        pos={int(m):i for i,m in enumerate(members)};k=len(members)
        U={g:np.zeros((k,k)) for g in ELEMENTS}
        for g in ELEMENTS:
            for i,m in enumerate(members):U[g][pos[int(maps[g][m])],i]=1.
        for s in SECTORS:
            chi=CHARACTERS[s];dim=2 if s=='E' else 1
            P=sum(chi[CLASS[g]]*U[g] for g in ELEMENTS)*dim/8
            if s=='E':P=P@(np.eye(k)+U['mx'])/2
            w,v=np.linalg.eigh((P+P.T)/2);v=v[:,w>.5]
            for j in range(v.shape[1]):
                nz=np.abs(v[:,j])>1e-14;rows,vals=members[nz],v[nz,j]
                cols[s][0].extend(rows);cols[s][1].extend([count[s]]*len(rows));cols[s][2].extend(vals);count[s]+=1
    return {s:sp.csc_matrix((cols[s][2],(cols[s][0],cols[s][1])),shape=(p.d,count[s])) for s in SECTORS}


def hamiltonian(p,a):
    rows=np.concatenate([p.index]+[p.index for _ in p.perms]);cols=np.concatenate([p.index]+list(p.perms))
    vals=np.concatenate([p.electric]+[np.full(p.d,-p.jb/a**2) for _ in p.perms])
    return sp.csr_matrix((vals,(rows,cols)),shape=(p.d,p.d))


def sector_spectra(p,a_values,maps=None):
    maps=maps or state_maps(p);B=sector_bases(p,maps)
    dims={s:B[s].shape[1] for s in SECTORS}
    assert sum(dims[s]*(2 if s=='E' else 1) for s in SECTORS)==p.d,dims
    out={}
    for a in a_values:
        H=hamiltonian(p,a);out[a]={}
        for s in SECTORS:
            hs=(B[s].T@(H@B[s])).toarray();hs=(hs+hs.T)/2
            if hs.shape[0]==0:out[a][s]=(np.zeros(0),np.zeros((0,0)) if a==a_values[-1] else None);del hs;continue   # empty sector (L = 2); older SciPy evr rejects n = 0
            out[a][s]=eigh(hs,driver='evr') if a==a_values[-1] else (eigh(hs,eigvals_only=True,driver='evr'),None)
            del hs
    return B,maps,out


def weights(e0,temperature):
    """Gibbs weights of H(a_initial) per sector (E row counted twice in Z)."""
    emin=min(e0[s].min() for s in SECTORS if len(e0[s]))
    boltz={s:np.exp(-(e0[s]-emin)/temperature) for s in SECTORS}
    z=sum(boltz[s].sum()*(2 if s=='E' else 1) for s in SECTORS)
    return {s:boltz[s]/z for s in SECTORS}


def full_vectors(B,maps,s,v):
    """Full-space eigenvectors of a sector (both E rows when s == 'E')."""
    u=B[s]@v;out=[u]
    if s=='E':
        r=np.empty_like(u);r[maps['r90']]=u;out.append(r)   # (U psi)[g s] = psi[s]
    return out


def adiabatic_observables(p,B,maps,spectra,w,obs,a_end,chunk=512):
    exp=np.zeros(len(obs));energy=0.
    for s in SECTORS:
        e,v=spectra[a_end][s]
        for k in range(0,v.shape[1],chunk):
            for u in full_vectors(B,maps,s,v[:,k:k+chunk]):
                exp+=w[s][k:k+chunk]@expectations(p,u.astype(complex),obs)
        energy+=(2 if s=='E' else 1)*w[s]@e
    return exp,energy


def sample(p,B,maps,spectra,w,a_end,count,rng,chunk=1024):
    """Columns psi = rho_ad^(1/2) r for complex Gaussian r (E[psi psi^dag] ~ rho_ad)."""
    r=(rng.normal(size=(p.d,count))+1j*rng.normal(size=(p.d,count)))/np.sqrt(2*p.d)
    psi=np.zeros_like(r)
    for s in SECTORS:
        _,v=spectra[a_end][s];sq=np.sqrt(w[s])[:,None]
        for k in range(0,v.shape[1],chunk):  # chunked: the full 4x4 E row would be 8.6 GB
            for u in full_vectors(B,maps,s,v[:,k:k+chunk]):
                psi+=u@(sq[k:k+chunk]*(u.T@r))
    return psi


def compare_global(size,je,jb,temperature,a_end):
    """Trace distance between the sector-resolved and the global-rank adiabatic states."""
    from evolving_null import Model
    m=Model(size,je,jb);p=m.p;B,maps,spec=sector_spectra(p,[1.,a_end])
    w=weights({s:spec[1.][s][0] for s in SECTORS},temperature)
    rho=np.zeros((p.d,p.d),complex)
    for s in SECTORS:
        for u in full_vectors(B,maps,s,spec[a_end][s][1]):rho+=(u*w[s])@u.T
    glob=m.adiabatic(a_end,temperature)
    return float(.5*np.abs(np.linalg.eigvalsh(rho-glob)).sum()),rho,m


def parser():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--size',type=int,default=4);ap.add_argument('--vectors',type=int,default=64)
    ap.add_argument('--batch',type=int,default=4);ap.add_argument('--seed',type=int,default=20261121)
    ap.add_argument('--temperature',type=float,default=1.8);ap.add_argument('--je',type=float,default=.35)
    ap.add_argument('--jb',type=float,default=2.);ap.add_argument('--a-end',type=float,default=2.)
    ap.add_argument('--tau',type=float,default=4.);ap.add_argument('--gap',type=float,default=2.8)
    ap.add_argument('--coupling',type=float,default=.08);ap.add_argument('--probe',default='plaquette',choices=['plaquette','electric'])
    ap.add_argument('--dt',type=float,default=.04);ap.add_argument('--outdir',required=True)
    ap.add_argument('--extra-settings',nargs='*',default=[],metavar='GAP:TAU',
                    help='further stopped-detector settings read on the same sampled vectors (records stopped_g{GAP}_t{TAU})')
    return ap


def run(args):
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True);t0=time.perf_counter()
    p=Patch(args.size,args.size,je=args.je,jb=args.jb)
    frozen=Patch(args.size,args.size,je=args.je,jb=args.jb/args.a_end**2)
    src={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest() for f in
         ['sector_adiabatic.py','history_tpq.py','thermal_estimators.py','square_probe.py','large_thermal.py']}
    write_json(out/'config.json',dict(config={k:v for k,v in vars(args).items() if k!='outdir'},source_sha256=src,
        command=sys.argv,python=sys.version,numpy=np.__version__,host=platform.node()))
    B,maps,spec=sector_spectra(p,[1.,args.a_end])
    print('spectra',round(time.perf_counter()-t0),'s',{s:B[s].shape[1] for s in SECTORS},flush=True)
    w=weights({s:spec[1.][s][0] for s in SECTORS},args.temperature)
    obs=observables(p);obs_exact,energy=adiabatic_observables(p,B,maps,spec,w,obs,args.a_end)
    # Sampled detector (stopped protocol on the frozen H(a_end)), same estimator as gibbs_reference_tpq.
    probe=next(x for x in p.probes if x[0]==args.probe);rng=np.random.default_rng(args.seed)
    extra=[(float(g),float(t)) for g,t in (x.split(':') for x in args.extra_settings)]
    rec=dict(norm=[],stopped=[],obs=[],energy=[],**{f'stopped_g{g:g}_t{t:g}':[] for g,t in extra})
    for k in range(0,args.vectors,args.batch):
        psi=sample(p,B,maps,spec,w,args.a_end,min(args.batch,args.vectors-k),rng)
        rec['norm'].append(np.sum(abs(psi)**2,axis=0))
        rec['energy'].append(np.sum(psi.conj()*frozen.h_action(0,psi,0),axis=0).real)
        rec['obs'].append(expectations(p,psi,obs))
        rec['stopped'].append(np.array(detector(frozen,psi,0.,args.tau,0.,1.5,args.dt,args.gap,args.coupling,probe)).T)
        for g,t in extra:rec[f'stopped_g{g:g}_t{t:g}'].append(np.array(detector(frozen,psi,0.,t,0.,1.5,args.dt,g,args.coupling,probe)).T)
        print('batch',k//args.batch,round(time.perf_counter()-t0),'s',flush=True)
    rec={k:np.concatenate(v) for k,v in rec.items()};np.savez(out/'adiabatic_records.npz',**rec)
    n=len(rec['norm']);boot=np.random.default_rng(args.seed+1);rows=[]
    for i in [np.arange(n)]+[boot.integers(0,n,n) for _ in range(1000)]:
        wt=rec['norm'][i].sum();up,down=rec['stopped'][i].sum(0)/wt/args.coupling**2
        rows.append([up,down,np.log(down/up)/args.gap,rec['energy'][i].sum()/wt])
    rows=np.array(rows);ext={}
    for g,t in extra:
        key=f'stopped_g{g:g}_t{t:g}';er=[]
        for i in [np.arange(n)]+[boot.integers(0,n,n) for _ in range(1000)]:
            wt=rec['norm'][i].sum();up,down=rec[key][i].sum(0)/wt/args.coupling**2;er.append([up,down,np.log(down/up)/g])
        er=np.array(er);ext[key]=dict(gap=g,tau=t,names=['P_up_per_coupling2','P_down_per_coupling2','beta_operational'],
                                    estimate=er[0].tolist(),standard_error=er[1:].std(0,ddof=1).tolist())
    res=dict(config=vars(args),sector_dims={s:B[s].shape[1] for s in SECTORS},
        exact=dict(names=[o[0] for o in obs],estimate=obs_exact.tolist(),energy=float(energy)),
        sampled_detector=dict(names=['P_up_per_coupling2','P_down_per_coupling2','beta_operational','energy'],
            estimate=rows[0].tolist(),standard_error=rows[1:].std(0,ddof=1).tolist(),vectors=n),
        extra_settings=ext,
        wall_seconds=time.perf_counter()-t0,
        caveats=['Ideal slow limit: Gibbs weights of H(a=1) carried by rank within each D4 sector.',
                 'Assumes no exact degeneracies within a sector other than the E pair.',
                 'Detector is sampled (rho^1/2 applied to Gaussian vectors), stopped protocol only.'])
    write_json(out/'sector_adiabatic.json',clean(res));print('saved',out/'sector_adiabatic.json',flush=True)
    return res


if __name__=='__main__':
    run(parser().parse_args())
