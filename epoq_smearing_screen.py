"""Exact (no sampling) screen of smeared-endpoint EPoQ variants on a dense patch (<= 3x3).

Every variant writes the sampler target as R = G Q G^T (magnetic basis, R = magnetic_transfer_density(p, beta, M)).
Pairs (u, v) are drawn with probability |Q_uv| / sum|Q|; the record is sign(Q_uv) times
  ( <phi_u|phi_v>,  Re <phi_u| b_k |phi_v> ),   phi_u = G|u>,
so the ratio estimator targets Tr(R b) / Tr(R) for every G (checked). <phi_u|phi_v> is classical and exact.
G = 1 is the current estimator (basis-state endpoints, plus/minus circuits). Circuits per pair: 2 (one per detector
preparation) when u = v, 4 when u != v (states phi_u +- phi_v, each normalised and prepared with its norm as weight).

Reported per variant: average sign, match fraction, circuits per pair, and the exact standard error of beta_op and W2x2
at a fixed number of circuits, shot-free and with S shots per circuit (multinomial covariance of the 4 joint outcomes).
Preparation cost is NOT included: product G is one layer of single-qubit rotations plus one ancilla for the
superposition; G = T^k needs non-unitary imaginary-time preparation (TPQ-like) and is shown only as a reference family.

  python3 epoq_smearing_screen.py --size 3 --temperatures 1.1 1.4 1.8 --out ../results/epoq_4x4_T1.1/smearing_screen_3x3.json
"""
import argparse,json
from pathlib import Path
import numpy as np
from square_probe import Patch
from thermal_estimators import evolve,effects,magnetic_transfer_density
import large_thermal as lt
from euclidean_step_check import rotation

UP=[2,3];DN=[4,5];WSIGN=np.tile([-1,1,-1,1],2)


def flip(p,mask,c,s):
    m=np.zeros((p.d,p.d));m[np.arange(p.d),np.arange(p.d)]=c;m[np.arange(p.d),p.index^mask]+=s;return m


def pieces(p,beta,M):
    eps=beta/M;D=np.diag(np.exp(eps*p.jb*p.z.sum(axis=0)/2))
    bnd=[a for a in p.adj if len(a)==1];blk=[a for a in p.adj if len(a)==2]
    F=np.eye(p.d)
    for a in p.adj:F=F@flip(p,sum(1<<b for b in a),np.cosh(eps*p.je),np.sinh(eps*p.je))
    T=D@F@D;return eps,D,T,bnd,blk


def boundary_factor(p,bnd,tau,sign=1.):
    E=np.eye(p.d)
    for a in bnd:E=E@flip(p,1<<a[0],np.cosh(tau*p.je),sign*np.sinh(tau*p.je))
    return E


def screen(p,R,G,Q,b,gap,shots,Qabs=None):
    """Qabs: sampling weight of the path sampler (default |Q|). With Qabs > |Q| the sampled path carries a random sign
    whose mean at (u, v) is Q/Qabs; the second moment then uses Qabs, the mean uses Q."""
    S=G.T@G;B=np.array([G.T@x@G for x in b]);aq=abs(Q) if Qabs is None else Qabs;w=aq/aq.sum();wm=Q/aq.sum()
    rec=np.concatenate([S[None],B])                                # (9, d, d), unsigned
    m=np.einsum('uv,kuv->k',wm,rec)
    target=np.array([np.trace(R@x) for x in b])/np.trace(R)
    bias=float(np.max(abs(m[1:]/m[0]-target)))
    beta=np.log(m[DN[0]+1:DN[1]+2].sum()/m[UP[0]+1:UP[1]+2].sum())/gap;W=.5*np.sum(WSIGN*m[1:])/m[0]
    gb=np.zeros(9);gb[[UP[0]+1,UP[1]+1]]=-1/m[[UP[0]+1,UP[1]+1]].sum()/gap;gb[[DN[0]+1,DN[1]+1]]=1/m[[DN[0]+1,DN[1]+1]].sum()/gap
    gw=np.r_[-W/m[0],.5*WSIGN/m[0]]
    d=p.d;diag=np.eye(d,dtype=bool);circ=np.where(diag,2,4);C=float((w*circ).sum())
    out=dict(sign=float(Q.sum()/aq.sum()),min_Q_over_max=float(Q.min()/Q.max()),match_fraction=float(w[diag].sum()),circuits_per_pair=C,max_target_error=bias,beta=float(beta),W2x2=float(W))
    Su=np.diag(S);Bu=np.einsum('kuu->ku',B)
    for name,g in [('beta',gb),('W2x2',gw)]:
        ve=float(np.einsum('uv,uv->',w,np.einsum('k,kuv->uv',g,rec)**2)-(g@m)**2)
        vs=np.zeros((d,d))
        for sgn,coef in [(1,.25),(-1,.25)]:                         # off-diagonal: states phi_u +- phi_v
            n=Su[:,None]+Su[None,:]+2*sgn*S;n=np.where(diag,1.,n)
            pi=(Bu[:,:,None]+Bu[:,None,:]+2*sgn*B)/n[None]
            vs+=np.where(diag,0.,coef**2*n**2*shot_quad(pi,g[1:]))
        n=Su;pi=Bu/n[None];vs+=np.diag(n**2*shot_quad(pi,g[1:]))   # diagonal: one state phi_u, record = n p_hat
        vs=float((w*vs).sum())/shots
        out[name]=dict(per_pair_var_exact=ve,per_pair_var_shot=vs,se_per_1e4_circuits_exact=float(np.sqrt(ve*C/1e4)),
                       se_per_1e4_circuits_shots=float(np.sqrt((ve+vs)*C/1e4)))
    return out


def shot_quad(pi,a):
    tot=0.
    for prep in [slice(0,4),slice(4,8)]:
        x=pi[prep];aa=a[prep].reshape((-1,)+(1,)*(pi.ndim-1))
        tot=tot+(aa**2*x).sum(0)-((aa*x).sum(0))**2
    return tot


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--size',type=int,default=3)
    ap.add_argument('--temperatures',type=float,nargs='+',default=[1.1,1.4,1.8]);ap.add_argument('--slices',type=int,default=16)
    ap.add_argument('--shots',type=int,default=2000);ap.add_argument('--dt',type=float,default=.04);ap.add_argument('--out',required=True)
    ap.add_argument('--check-records',default=None,help='sampled records npz pattern with {T} for a cross-check of the G = 1 row');a=ap.parse_args()
    if a.size>3:raise SystemExit('dense screen limited to <= 3x3')
    c=lt.full_config(dict(size=a.size,basis='magnetic'));p=Patch(a.size,a.size,je=c['je'],jb=c['jb']);gap=c['gap']
    h0,q,t0,t1=c['h0'],lt.HISTORY[c['history']],c['detector_start'],c['detector_stop'];probe=next(x for x in p.probes if x[0]==c['probe'])
    pre=evolve(p,np.eye(p.d,dtype=complex),0,t0,h0,q,a.dt);bs=[]
    for s in [0,1]:bs.extend(effects(p,evolve(p,pre,t0,t1,h0,q,a.dt,c['gap'],c['coupling'],probe,s),p.observables[2]))
    W=rotation(p);b=[(W@x@W).real for x in bs];M=a.slices;res=dict(config=c,size=a.size,slices=M,shots=a.shots,rows=[])
    for T in a.temperatures:
        beta=1/T;eps,D,Tm,bnd,blk=pieces(p,beta,M);R=np.linalg.matrix_power(Tm,M)
        assert np.allclose(R/np.trace(R),(lambda x:x/np.trace(x))(magnetic_transfer_density(p,beta,M)))
        variants=[('basis endpoints (current)',np.eye(p.d),R,None)]
        for f in [1,2,4,8]:
            tau=f*eps;G=D@boundary_factor(p,bnd,tau)
            Ginv=np.linalg.inv(G);Q=Ginv@R@Ginv.T;variants.append((f'product smearing: D + boundary flips, tau={f} eps (ideal |Q| sampler)',G,Q,None))
            if f>1:
                Q1=np.linalg.inv(D@boundary_factor(p,bnd,eps));Q1=Q1@R@Q1.T            # positive path weight (tau = eps)
                E=boundary_factor(p,bnd,tau-eps,-1.);Ea=boundary_factor(p,bnd,tau-eps,1.)
                assert np.allclose(E@Q1@E,Q,atol=1e-12*abs(Q).max())
                variants.append((f'  tau={f} eps, path sampler with signed end flips',G,Q,Ea@Q1@Ea))
        for k in [1,2,4,M//2]:
            G=np.linalg.matrix_power(Tm,k);variants.append((f'full smearing T^{k}'+(' (= basis-seeded e^{-beta H/2}|u>)' if k==M//2 else ''),G,np.linalg.matrix_power(Tm,M-2*k),None))
        row=dict(T=T,variants={})
        print(f'T0={T}')
        for name,G,Q,Qa in variants:
            o=screen(p,R,G,Q,b,gap,a.shots,Qa);row['variants'][name]=o
            print(f'  {name:62s} sign {o["sign"]:+.3f} match {o["match_fraction"]:.3f} circ/pair {o["circuits_per_pair"]:.2f} | '
                  f'beta se/1e4 circ: exact {o["beta"]["se_per_1e4_circuits_exact"]:.5f} shots {o["beta"]["se_per_1e4_circuits_shots"]:.4f} | '
                  f'W2x2: {o["W2x2"]["se_per_1e4_circuits_exact"]:.4f} {o["W2x2"]["se_per_1e4_circuits_shots"]:.4f}  (target err {o["max_target_error"]:.0e})')
        if a.check_records:
            z=np.load(a.check_records.format(T=T));X=z['EPoQ_exact_dt0.04'].reshape(-1,9);n=len(X)
            up=X[:,3:5].sum(1);dn=X[:,5:7].sum(1);f=(dn/dn.mean()-up/up.mean())/gap
            Xs=z['EPoQ_dt0.04'].reshape(-1,9);us=Xs[:,3:5].sum(1);ds=Xs[:,5:7].sum(1);fs=(ds/ds.mean()-us/us.mean())/gap
            bp=z['boundary_pairs'].reshape(-1,2);Cs=np.mean(np.where(bp[:,0]==bp[:,1],2,4))
            o=row['variants']['basis endpoints (current)']['beta']
            row['records_check']=dict(pairs=n,sampled_iid_se_exact=float(f.std(ddof=1)/np.sqrt(n)),predicted_exact=float(np.sqrt(o['per_pair_var_exact']/n)),
                                      sampled_iid_se_shots=float(fs.std(ddof=1)/np.sqrt(n)),predicted_shots=float(np.sqrt((o['per_pair_var_exact']+o['per_pair_var_shot'])/n)))
            print('  records check (G = 1, beta se at the sampled pair count):',{k:round(v,5) if isinstance(v,float) else v for k,v in row['records_check'].items()})
        res['rows'].append(row)
    Path(a.out).write_text(json.dumps(res,indent=1));print('saved',a.out)


if __name__=='__main__':
    main()
