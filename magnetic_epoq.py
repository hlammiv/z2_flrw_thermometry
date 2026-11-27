"""Validate actual magnetic-basis open Euclidean sampling on a 3x3 patch."""
import json,time
from pathlib import Path
import numpy as np
from scipy.linalg import hadamard
from square_probe import Patch
from compare_thermal import reference
from thermal_estimators import MagneticEuclideanSampler,magnetic_transfer_density,epoq_records,summarize
from analyze_thermal import clean

def run():
    start=time.perf_counter();p=Patch(3,3,jb=2.);beta=1/1.8;rng=np.random.default_rng(20261031)
    e,v=np.linalg.eigh(p.dense_h());rho=(v*np.exp(-beta*(e-e.min())))@v.conj().T;rho=rho.real/np.trace(rho).real
    bs,truth=reference(p,rho,.2,.04);h=hadamard(p.d)/np.sqrt(p.d)
    effects=[np.array([h@bb@h for bb in b]) for b in bs]
    rows=[];saved={};chains=32;draws=256;thin=5;burn=1000;shots=2000
    for m in [8,16,32]:
        print('magnetic M',m,flush=True)
        r=magnetic_transfer_density(p,beta,m);r/=np.trace(r)
        vals=np.concatenate([[1.],*[np.einsum('ij,kji->k',r,b).real for b in effects]])
        target=summarize(np.tile(vals,(2,1)),2.8,2)['estimate']
        sampler=MagneticEuclideanSampler(p,beta,m,chains,rng)
        for _ in range(burn):sampler.sweep()
        records=[];exact=[]
        for _ in range(draws):
            for _ in range(thin):sampler.sweep()
            pairs=sampler.pairs()
            records.append(epoq_records(effects,pairs,shots,rng));exact.append(epoq_records(effects,pairs,None,rng))
        records=np.array(records);exact=np.array(exact)
        saved[f'M{m}']=records;saved[f'M{m}_exact']=exact
        rows.append(dict(slices=m,target=target,euclidean_shift=(np.array(target)-truth).tolist(),
            normalization_exact=float(1/r.sum()),normalization_sample=float(records[:,:,0].mean()),
            summary=summarize(records.mean(axis=0),2.8,1000,20261031),
            exact_readout=summarize(exact.mean(axis=0),2.8,1000,20261031),
            halves=[summarize(x.mean(axis=0),2.8,1000,20261031) for x in np.array_split(records,2)]))
    path=Path(__file__).resolve().parent/'magnetic_epoq_3x3'
    path.with_suffix('.json').write_text(json.dumps(clean(dict(rows=rows,truth=truth,chains=chains,draws=draws,thin=thin,burn=burn,
        shots=shots,wall_seconds=time.perf_counter()-start,
        caveat='Independent chain bootstrap; burn-in not rigorously bounded. Dense effects are a measurement oracle; path sampler uses no dense R.')),indent=2)+'\n')
    np.savez_compressed(str(path)+'_records.npz',**saved)
    print('saved',path,flush=True)

if __name__=='__main__':run()
