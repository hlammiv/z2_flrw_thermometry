"""ETH check and long-time (diagonal-ensemble) test at a_end, per D4 sector.

1. Eigenstate expectation values (EEVs) of the history_tpq observables in every
   eigenstate of H(a_end), from sector-resolved diagonalisation. In energy bins we
   report the mean and the eigenstate-to-eigenstate spread; ETH predicts the
   spread shrinks roughly as exp(-S/2) with system size.
2. For each matched-endpoint history: the observables at a_end, their long-time
   average under the frozen H(a_end) (the diagonal ensemble: degenerate
   eigenspaces kept whole), the Gibbs value at the same energy, and the
   sector-resolved adiabatic null. L <= 3 evolves the exact density matrix; L = 4
   uses TPQ vectors (--vectors) for the histories.
Run from research/:
  OPENBLAS_NUM_THREADS=1 python3 eth_check.py --size 3 --outdir ../results/local_20261122/eth_3x3
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from square_probe import Patch
from history_tpq import observables,expectations,time_at,HISTORY
from thermal_estimators import evolve,tpq
from sector_adiabatic import SECTORS,sector_spectra,full_vectors,weights
from large_thermal import clean

T0=time.perf_counter()
def log(*x):print(f'[{time.perf_counter()-T0:7.0f} s]',*x,flush=True)


def eigen_data(p,obs,a_end,chunk=1024):
    """Per sector: energies at a=1 and a_end, EEVs at a_end, eigenvectors at a_end.

    For E each level is a degenerate pair (the mx = +1 row and its 90-degree image);
    'eev' is the average over the pair, i.e. Tr(P_level O)/2, which is what traces
    (Gibbs, null, binned means) need. Observables that are not rotation invariant
    differ between the two rows."""
    B,maps,spec=sector_spectra(p,[1.,a_end]);out={}
    for s in SECTORS:
        e,v=spec[a_end][s]
        if not len(e):continue
        eev=np.zeros((len(e),len(obs)))
        for k in range(0,len(e),chunk):
            us=full_vectors(B,maps,s,v[:,k:k+chunk])
            eev[k:k+chunk]=sum(expectations(p,u.astype(complex),obs) for u in us)/len(us)
        out[s]=dict(e1=spec[1.][s][0],e=e,eev=eev,v=v)
    return B,maps,out


def canonical(data,T,obs_idx=None):
    """Gibbs average of energy and EEVs over all levels (E row counted twice)."""
    emin=min(d['e'].min() for d in data.values());z=0.;E=0.;O=0.
    for s,d in data.items():
        w=np.exp(-(d['e']-emin)/T)*(2 if s=='E' else 1);z+=w.sum();E+=w@d['e'];O=O+w@d['eev']
    return E/z,O/z


def eth_bins(data,width):
    e=np.concatenate([d['e'] for d in data.values()]);eev=np.concatenate([d['eev'] for d in data.values()])
    edges=np.arange(e.min(),e.max()+width,width);rows=[]
    for lo in edges[:-1]:
        sel=(e>=lo)&(e<lo+width)
        if sel.sum()>=3:rows.append(dict(e_mid=lo+width/2,count=int(sel.sum()),mean=eev[sel].mean(0).tolist(),spread=eev[sel].std(0,ddof=1).tolist()))
    return rows


def diagonal_ensemble_dense(p,data,B,maps,rho,obs,tol=1e-9):
    """Tr(P_b rho P_b O) summed over eigenspaces b of H(a_end), from the full basis."""
    vecs=[];es=[]
    for s,d in data.items():
        for u in full_vectors(B,maps,s,d['v']):vecs.append(u);es.append(d['e'])
    V=np.hstack(vecs).astype(complex);e=np.concatenate(es);o=np.argsort(e,kind='stable');V,e=V[:,o],e[o]
    r=V.conj().T@rho@V;cuts=np.flatnonzero(np.diff(e)>tol)+1;D=np.zeros_like(r)
    for blk in np.split(np.arange(len(e)),cuts):D[np.ix_(blk,blk)]=r[np.ix_(blk,blk)]
    rd=V@D@V.conj().T;eye=np.eye(p.d,dtype=complex)
    return np.array([np.trace(rd@np.column_stack([p.pauli(c,*o[1:]) for c in eye.T])).real for o in obs]),rd


def run(a):
    out=Path(a.outdir);out.mkdir(parents=True,exist_ok=True)
    p=Patch(a.size,a.size,je=a.je,jb=a.jb);frozen=Patch(a.size,a.size,je=a.je,jb=a.jb/a.a_end**2)
    from matrix_free import make_patch
    pe=make_patch(a.size,a.size,je=a.je,jb=a.jb,matrix_free=a.size>=4)     # evolution (numba when L >= 4)
    fe=make_patch(a.size,a.size,je=a.je,jb=a.jb/a.a_end**2,matrix_free=a.size>=4)
    obs=observables(p);names=[o[0] for o in obs]
    B,maps,data=eigen_data(p,obs,a.a_end);log('eigenstates',{s:len(d['e']) for s,d in data.items()})
    # adiabatic null (sector rank) and Gibbs references
    w=weights({s:(data[s]['e1'] if s in data else np.array([])) for s in SECTORS},a.temperature)
    null_obs=sum((2 if s=='E' else 1)*w[s]@d['eev'] for s,d in data.items())
    null_e=sum((2 if s=='E' else 1)*w[s]@d['e'] for s,d in data.items())
    def gibbs_at_energy(E):
        T=brentq(lambda T:canonical(data,T)[0]-E,.05,50.);return T,canonical(data,T)[1]
    Tn,gn=gibbs_at_energy(null_e)
    res=dict(config=vars(a),names=names,sector_dims={s:len(d['e']) for s,d in data.items()},
             eth_bins=eth_bins(data,a.bin_width),
             null=dict(energy=float(null_e),T_energy=Tn,obs=null_obs.tolist(),gibbs_at_energy=gn.tolist()))
    np.savez(out/'eev.npz',**{f'{s}_e':d['e'] for s,d in data.items()},**{f'{s}_eev':d['eev'] for s,d in data.items()},names=np.array(names))
    # histories
    h=a.hubble;hist={}
    if a.size<=3:
        H1=p.dense_h();e1,v1=np.linalg.eigh(H1);wt=np.exp(-(e1-e1.min())/a.temperature);wt/=wt.sum()
        psi0=(v1*np.sqrt(wt)).astype(complex)
    else:
        psi0=tpq(pe,1/a.temperature,a.vectors,np.random.default_rng(a.seed))
    for name in a.histories+(['slow_matter'] if a.slow else []):
        q=HISTORY['matter' if name=='slow_matter' else name];hh=a.slow if name=='slow_matter' else h
        h0=hh*a.a_end**q;t_end=time_at(a.a_end,h0,q)
        psi=evolve(pe,psi0,0,t_end,h0,q,a.dt);norm=np.sum(abs(psi)**2)
        now=expectations(pe,psi,obs).sum(0)/norm
        energy=float(np.sum(psi.conj()*fe.h_action(0,psi,0)).real/norm)
        if a.size<=3 and not a.blockwise:
            de,_=diagonal_ensemble_dense(p,data,B,maps,psi@psi.conj().T,obs)
        else:
            de=np.zeros(len(obs))
            for s,d in data.items():     # E rows: 2x2 blocks per level (rows exactly degenerate)
                for k0 in range(0,len(d['e']),512):
                    us=full_vectors(B,maps,s,d['v'][:,k0:k0+512])
                    amps=[u.T@psi for u in us]   # (levels, vectors) per row
                    if s!='E':
                        de+=(abs(amps[0])**2).sum(1)@d['eev'][k0:k0+512]
                    else:   # 2x2 block per level: |c1|^2 O11 + |c2|^2 O22 + 2 Re(c1* c2 O12)
                        U1,U2=us[0].astype(complex),us[1].astype(complex);c1,c2=amps
                        for i,o in enumerate(obs):
                            P1,P2=p.pauli(U1,*o[1:]),p.pauli(U2,*o[1:])
                            O11=np.sum(U1.conj()*P1,0).real;O22=np.sum(U2.conj()*P2,0).real;O12=np.sum(U1.conj()*P2,0)
                            de[i]+=np.sum(abs(c1)**2*O11[:,None]+abs(c2)**2*O22[:,None]+2*(c1.conj()*c2*O12[:,None]).real)
            de/=norm
        Te,ge=gibbs_at_energy(energy)
        hist[name]=dict(energy=energy,T_energy=Te,now=now.tolist(),diagonal=de.tolist(),gibbs_at_energy=ge.tolist(),
                        now_minus_gibbs=(now-ge).tolist(),diagonal_minus_gibbs=(de-ge).tolist(),now_minus_null=(now-null_obs).tolist())
        log(name,'E',round(energy,4),'T_E',round(Te,4))
    res['histories']=hist
    res['caveats']=['Diagonal ensemble keeps degenerate eigenspaces whole (tolerance 1e-9 for L<=3; E rows paired for L=4).',
                    'L=4 histories use TPQ vectors; accidental degeneracies beyond the E pairs are ignored there.',
                    'ETH spread is the standard deviation of EEVs over all sectors within an energy bin.']
    (out/'eth_check.json').write_text(json.dumps(clean(res),indent=1))
    ix=[names.index(k) for k in ['plaquette','electric','Wilson_2x2','Wilson_2x2_centred'] if k in names]
    print(f'L={a.size}: null T_E {Tn:.3f}; null-Gibbs',' '.join(f'{names[i]} {null_obs[i]-gn[i]:+.4f}' for i in ix))
    for n_,r in hist.items():
        print(f'{n_:12s} T_E {r["T_energy"]:.3f}  now-Gibbs',' '.join(f'{r["now_minus_gibbs"][i]:+.4f}' for i in ix),
              ' | diag-Gibbs',' '.join(f'{r["diagonal_minus_gibbs"][i]:+.4f}' for i in ix))
    log('saved',out/'eth_check.json')


def parser():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--size',type=int,default=3);ap.add_argument('--je',type=float,default=.35);ap.add_argument('--jb',type=float,default=2.)
    ap.add_argument('--temperature',type=float,default=1.8);ap.add_argument('--a-end',type=float,default=2.)
    ap.add_argument('--hubble',type=float,default=.1);ap.add_argument('--slow',type=float,default=.0125)
    ap.add_argument('--histories',nargs='+',default=list(HISTORY));ap.add_argument('--dt',type=float,default=.04)
    ap.add_argument('--vectors',type=int,default=32);ap.add_argument('--seed',type=int,default=20261122)
    ap.add_argument('--bin-width',type=float,default=.5);ap.add_argument('--blockwise',action='store_true',help='use the L>=4 per-level diagonal ensemble (validation at small L)');ap.add_argument('--outdir',required=True)
    return ap


if __name__=='__main__':
    run(parser().parse_args())
