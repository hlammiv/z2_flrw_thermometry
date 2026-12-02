"""history_tpq on the GPU (gpu_backend): same records, config and output layout.

Runs are resumable and merge with CPU runs of the same config (`history_tpq.py merge`):
the TPQ draw is identical for a given seed, and the numbers agree with the CPU path to
~1e-12. The backend is recorded in config.json outside the physics config.
Run (from research/, with the CuPy venv):
  python3 history_gpu.py --size 5 --tpq 2 --batch 1 --seed SEED --hubble 0.1 --reference-hubble 0 --outdir DIR
"""
import json,platform,sys,time,hashlib
from pathlib import Path
import numpy as np
import cupy as cp
import gpu_backend as gb
import history_tpq as ht


def vectors(p,field,args):
    obs=ht.observables(p);probe=next(x for x in p.probes if x[0]==args.probe)
    frozen=p.with_jb(p.jb/args.a_end**2)
    out=dict(norm=np.sum(abs(field)**2,axis=0))
    for name,q,h0 in ht.schedule(args):
        tc=ht.time_at(args.a_end,h0,q);t0=tc-args.tau/2
        if t0<0:   # only the during window needs t >= 0 at its start; stopped-only runs evolve straight to tc
            if 'during' in ht.protocols(args):raise ValueError(f'{name}: window starts before t=0; lower --tau or --hubble')
            t0=0.
        pre=gb.evolve(p,field,0,t0,h0,q,args.dt);end=gb.evolve(p,pre,t0,tc,h0,q,args.dt)
        out[f'{name}/obs']=p.expect(end,obs)
        out[f'{name}/energy']=frozen.energy(end,frozen.jb)
        if 'during' in ht.protocols(args):
            out[f'{name}/during']=np.array(gb.detector(p,pre,t0,t0+args.tau,h0,q,args.dt,args.gap,args.coupling,probe)).T
        del pre
        if 'stopped' in ht.protocols(args):
            out[f'{name}/stopped']=np.array(gb.detector(frozen,end,0.,args.tau,0.,1.5,args.dt,args.gap,args.coupling,probe)).T
        del end;cp.get_default_memory_pool().free_all_blocks()
    return out


def run(args):
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    p=gb.GpuPatch(args.size,args.size,je=args.je,jb=args.jb);rng=np.random.default_rng(args.seed)
    config=ht.run_config(args)
    src={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest() for f in
         ['history_gpu.py','gpu_backend.py','history_tpq.py','matrix_free.py','cosmology_scan.py']}
    cfg_path=out/'config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text())['config']!=config:
        sys.exit('outdir holds a run with a different config; use a new --outdir')
    ht.write_json(cfg_path,dict(config=config,source_sha256=src,command=sys.argv,python=sys.version,numpy=np.__version__,
        cupy=cp.__version__,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),backend='gpu',host=platform.node()))
    for b,k in enumerate(range(0,args.tpq,args.batch)):
        count=min(args.batch,args.tpq-k);f=out/f'batch_{b:04d}.npz'
        if f.exists():
            # keep the RNG stream identical on resume without spending the filter
            rng.normal(size=(p.d,count));rng.normal(size=(p.d,count));continue
        field=gb.tpq(p,1/args.temperature,count,rng)
        rec=vectors(p,field,args);np.savez(str(f)+'.tmp.npz',**rec);Path(str(f)+'.tmp.npz').rename(f)
        print('batch',b,round(time.perf_counter()-started),'s',flush=True)
    return ht.summarize(ht.load(out),args,out,time.perf_counter()-started)


if __name__=='__main__':
    run(ht.parser().parse_args())
