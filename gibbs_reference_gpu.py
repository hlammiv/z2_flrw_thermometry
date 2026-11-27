"""gibbs_reference_tpq on the GPU (gpu_backend): same records, config, output layout and draws.

Static Gibbs reference of the frozen H(a_end): per temperature, TPQ vectors
exp(-H/2T) r (the raw r shared across temperatures), their norm, energy, the
history_tpq observables and the stopped-protocol detector numerators. Merges
with CPU runs of the same config (`gibbs_reference_tpq.py merge`). The backend is
written to backend.json, outside the physics config.
Run (from research/, with the CuPy venv):
  python3 gibbs_reference_gpu.py --size 5 --tpq 4 --batch 1 --seed SEED --temperatures 0.9 1 1.1 1.2 1.4 --outdir DIR
"""
import json,platform
from pathlib import Path
import numpy as np
import cupy as cp
import gpu_backend as gb
import gibbs_reference_tpq as gr
from history_tpq import observables,write_json


def frozen(args):
    return gb.GpuPatch(args.size,args.size,je=args.je,jb=args.jb/args.a_end**2)


def vectors(p,raw_rng_state,count,args):
    obs=observables(p);probe=next(x for x in p.probes if x[0]==args.probe);out={}
    for T in args.temperatures:
        rng=np.random.default_rng();rng.bit_generator.state=raw_rng_state   # same raw vectors at every T
        psi=gb.tpq(p,1/T,count,rng);k=f'T{T:g}';g=cp.asarray(psi)
        out[f'{k}/norm']=np.sum(abs(psi)**2,axis=0)
        out[f'{k}/energy']=p.energy(g,p.jb)
        out[f'{k}/obs']=p.expect(g,obs);del g
        out[f'{k}/stopped']=np.array(gb.detector(p,psi,0.,args.tau,0.,1.5,args.dt,args.gap,args.coupling,probe)).T
        del psi;cp.get_default_memory_pool().free_all_blocks()
    return out


def skip(p,beta,count,rng):
    """Advance the stream exactly as one TPQ draw does (two normal arrays), without filtering."""
    rng.normal(size=(p.d,count));rng.normal(size=(p.d,count))


if __name__=='__main__':
    args=gr.parser().parse_args()
    gr.frozen,gr.vectors,gr.tpq=frozen,vectors,skip
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'backend.json',dict(backend='gpu',cupy=cp.__version__,host=platform.node(),
        device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()))
    gr.run(args)
