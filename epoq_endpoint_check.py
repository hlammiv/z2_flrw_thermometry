"""Exact endpoint statistics of the magnetic ErhoOQ target against the stored 4x4 T0 = 1.1 sampler pairs.

The magnetic sampler draws open-path endpoint pairs (i, j) with probability R_ij / S, R = R_M in the magnetic
basis, S = sum_ij R_ij. For diagonal functions f, g of one endpoint, E[f(i) g(j)] = <f|R|g> / <1|R|1>, which
needs only a few matrix-vector products (vectors rotated into the simulator basis exactly as epoq_states does).
Compared with the stored boundary_pairs of results/epoq_4x4_T1.1/merged_final; errors from independent chains.
p_match = Tr R / S uses the random-vector estimate of Tr R from results/tpq_epoq_gap_4x4 (64 vectors).

  python3 epoq_endpoint_check.py --check3
  python3 epoq_endpoint_check.py --out ../results/tpq_epoq_gap_4x4/endpoint_check.json
"""
import argparse,json
from pathlib import Path
import numpy as np
from square_probe import Patch
from thermal_estimators import magnetic_transfer_density
from tpq_epoq_gap_check import slice_power

ROOT=Path(__file__).resolve().parent.parent


def rotate(p,v):
    """Magnetic-config basis -> simulator basis, the rotation of large_thermal.epoq_states."""
    v=v.astype(complex)
    for bit,perm in enumerate(p.perms):v=(p.z[bit,:,None]*v+v[perm])/np.sqrt(2)
    return v


def spins(p,idx):
    return 1-2*((np.asarray(idx)[...,None]>>np.arange(p.n))&1)   # (..., n) magnetic Z eigenvalues


def functions(p):
    s=spins(p,np.arange(p.d));m=s.sum(axis=1)
    f={f'Z_{q}':s[:,q] for q in range(p.n)};f['M']=m;f['M2']=m**2;f['one']=np.ones(p.d);return f


def exact(p,beta,m):
    f=functions(p);vec={k:rotate(p,v[:,None]) for k,v in f.items()}
    Rone=slice_power(p,vec['one'],beta,m,m)
    S=float(np.vdot(vec['one'],Rone).real)
    single={k:float(np.vdot(v,Rone).real/S) for k,v in vec.items() if k!='one'}
    RM=slice_power(p,vec['M'],beta,m,m)
    return S,single,float(np.vdot(vec['M'],RM).real/S)


def check3():
    p=Patch(3,3,je=.35,jb=2.);beta=1/1.1
    for m in [8,16]:
        R=magnetic_transfer_density(p,beta,m);S=R.sum();f=functions(p)
        dense={k:float(f[k]@R.sum(axis=1)/S) for k in f if k!='one'};MM=float(f['M']@R@f['M']/S)
        S2,single,MM2=exact(p,beta,m)
        err=max(abs(dense[k]-single[k]) for k in dense)
        print(f'3x3 M={m}: S rel diff {abs(S2-S)/S:.1e}, max single-endpoint diff {err:.1e}, M(i)M(j) diff {abs(MM-MM2):.1e}')


def chain_mean(x):
    c=x.mean(axis=0);return float(c.mean()),float(c.std(ddof=1)/np.sqrt(len(c)))


def run(a):
    p=Patch(4,4,je=.35,jb=2.);beta=1/1.1
    S,single,MM=exact(p,beta,16)
    z=np.load(ROOT/'results/epoq_4x4_T1.1/merged_final/large_thermal_4x4_magnetic_merged_records.npz')
    pairs=z['boundary_pairs'];s0=spins(p,pairs[...,0]);s1=spins(p,pairs[...,1])   # (draw, chain, n)
    rows=[]
    for k,v in single.items():
        if k.startswith('Z_'):q=int(k[2:]);x=.5*(s0[...,q]+s1[...,q])
        elif k=='M':x=.5*(s0.sum(-1)+s1.sum(-1))
        else:x=.5*(s0.sum(-1)**2+s1.sum(-1)**2)
        mu,se=chain_mean(x);rows.append(dict(stat=k,exact=v,sampled=mu,se=se,z=(mu-v)/se))
    mu,se=chain_mean(s0.sum(-1)*s1.sum(-1));rows.append(dict(stat='M(i)M(j)',exact=MM,sampled=mu,se=se,z=(mu-MM)/se))
    g=json.load(open(ROOT/'results/tpq_epoq_gap_4x4/summary.json'))
    rec=np.load(ROOT/'results/tpq_epoq_gap_4x4/records.npz')['R16'][:,0]*p.d   # |T^8 r|^2 d, mean Tr R
    tr,trse=rec.mean(),rec.std(ddof=1)/np.sqrt(len(rec))
    mu,se=chain_mean((pairs[...,0]==pairs[...,1]).astype(float))
    rows.append(dict(stat='p_match',exact=float(tr/S),exact_se=float(trse/S),sampled=mu,se=se,z=float((mu-tr/S)/np.hypot(se,trse/S))))
    zs=np.array([r['z'] for r in rows if r['stat'].startswith('Z_')])
    out=dict(note='Endpoint statistics of the magnetic M=16 target vs stored sampler pairs; errors over 352 independent chains.',
             S=S,rows=rows,plaquette_chi2=float(np.sum(zs**2)),plaquette_dof=len(zs),trace_vectors=g['vectors'])
    for r in rows:print(f"{r['stat']:9s} exact {r['exact']:+.5f}  sampled {r['sampled']:+.5f}({r['se']:.5f})  z {r['z']:+.2f}")
    print(f'plaquette chi2 {out["plaquette_chi2"]:.1f} / {len(zs)}')
    Path(a.out).write_text(json.dumps(out,indent=1));print('saved',a.out)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]);ap.add_argument('--check3',action='store_true')
    ap.add_argument('--out',default=str(ROOT/'results/tpq_epoq_gap_4x4/endpoint_check.json'));a=ap.parse_args()
    check3() if a.check3 else run(a)
