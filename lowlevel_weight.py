"""Thermal weight of the Lanczos-deflated low levels at one scale factor (analysis only, no new simulation).

Z(T) = Z_low(T) + Z_rest(T). Z_low sums exp(-e/T) over the K lowest levels of every sector (Lanczos files, with
the E sector counted twice). Z_rest integrates exp(-E/T) against the KPM counting function of the remaining
states (the stochastic moments with the low levels deflated, as in the function-based null). The script
reports the fraction of Z, and of the energy, carried by the low levels. When this fraction is close to 1, a Gibbs state
built from the low levels alone is accurate to the missing fraction.

Jackson smoothing spreads the rest density over about pi w / M below its true lower edge. This overstates Z_rest
at low T, so the reported low-level fraction is a lower bound up to probe noise.

  python3 lowlevel_weight.py --outdir NULL_DIR --a 4 --temperatures 0.5 0.6 0.65 0.7 0.8 1.0
"""
import argparse,json
from pathlib import Path
import numpy as np
from function_null import SECTORS,MULT,counting
from function_null_pipeline import sector_moments,sector_dims,tag


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--outdir',required=True);ap.add_argument('--a',type=float,default=4.)
    ap.add_argument('--temperatures',type=float,nargs='+',default=[.5,.55,.6,.65,.7,.8,1.,1.2])
    ap.add_argument('--grid',type=int,default=40000);ap.add_argument('--out',default=None);a=ap.parse_args()
    out=Path(a.outdir);cfg=json.loads(next(out.glob('manifest_moments_*.json')).read_text())['config'];dims=sector_dims(out,cfg)
    low={}
    for s in SECTORS:
        z=np.load(out/f'lanczos_a{tag(a.a)}_{s}.npz');low[s]=(z['e'],{k[3:]:z[k] for k in z.files if k.startswith('ov_')})
    mu,scale,rest,M,used=sector_moments(out,a.a,dims,low)
    E,N=counting(mu,scale,M,a.grid,dims=rest)
    e0=min(low[s][0].min() for s in SECTORS);c,w=scale
    print(f'a = {a.a}: ground {e0:.4f}, scale c {c:.3f} w {w:.3f} (Jackson width ~ {np.pi*w/M:.3f}), {M} moments, {len(used)} moment files')
    for s in SECTORS:print(f'  {s}: K = {len(low[s][0])}, levels {low[s][0][0]:.3f} .. {low[s][0][-1]:.3f}, rest dimension {rest[s]:.0f}')
    rows=[]
    print('   T    Z_low/Z    E_low/E   (low = lowest K per sector, E counted twice)')
    for T in a.temperatures:
        zl=el=zr=er=0.
        for s in SECTORS:
            b=np.exp(-(low[s][0]-e0)/T);zl+=MULT[s]*b.sum();el+=MULT[s]*(b*low[s][0]).sum()
            dN=np.diff(N[s]);Em=.5*(E[1:]+E[:-1]);b=np.exp(-(Em-e0)/T)
            zr+=MULT[s]*(dN*b).sum();er+=MULT[s]*(dN*b*Em).sum()
        f=zl/(zl+zr);ef=el/(el+er);rows.append(dict(T=T,Z_low_fraction=f,E_low_fraction=ef,mean_energy=(el+er)/(zl+zr)))
        print(f'  {T:4.2f}  {f:.4f}    {ef:.4f}   <E> {(el+er)/(zl+zr):8.3f}')
    if a.out:Path(a.out).write_text(json.dumps(dict(a=a.a,ground=e0,scale=[c,w],moments=M,rows=rows),indent=1));print('saved',a.out)


if __name__=='__main__':
    main()
