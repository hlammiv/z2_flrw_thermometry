"""Check and time gpu_large_thermal.GpuEvaluate against large_thermal.evaluate on the same columns.

  python3 check_gpu_large_thermal.py --size 4 --cpu-columns 4 --batches 8 64 256
"""
import argparse,time
import numpy as np
import large_thermal as lt
from square_probe import Patch
from gpu_large_thermal import GpuEvaluate


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--size',type=int,default=4);ap.add_argument('--cpu-columns',type=int,default=4)
    ap.add_argument('--batches',type=int,nargs='+',default=[8,64,256]);ap.add_argument('--temperature',type=float,default=1.1);a=ap.parse_args()
    c=lt.full_config(dict(size=a.size,temperature=a.temperature,basis='magnetic'));p=Patch(a.size,a.size,je=c['je'],jb=c['jb']);G=GpuEvaluate(p)
    rng=np.random.default_rng(1);pairs=rng.integers(0,2**(p.n),size=(max(a.batches),2));pairs[:3,1]=pairs[:3,0]
    plus,minus,diag=lt.epoq_states(p,pairs,'magnetic')
    k=a.cpu_columns;t=time.perf_counter();rc,ec,sc=lt.evaluate(p,plus[:,:k],.04,2000,np.random.default_rng(5),c);tc=time.perf_counter()-t
    t=time.perf_counter();rg,eg,sg=G(p,plus[:,:k],.04,2000,np.random.default_rng(5),c);tg=time.perf_counter()-t
    print(f'{k} columns: CPU {tc:.1f} s, GPU {tg:.1f} s (includes CUDA compile on first call)')
    print('max |exact CPU - GPU| / max|exact|:',float(np.max(abs(ec-eg))/np.max(abs(ec))),'  spatial:',float(np.max(abs(sc-sg))),'  shot records equal:',bool(np.allclose(rc,rg)))
    print('beta numerators CPU',ec[:,3:5].sum(1)[:2],'GPU',eg[:,3:5].sum(1)[:2])
    for b in a.batches:
        G(p,plus[:,:b],.04,2000,np.random.default_rng(5),c)            # warm
        t=time.perf_counter();G(p,plus[:,:b],.04,2000,np.random.default_rng(5),c);dt=time.perf_counter()-t
        print(f'GPU batch {b:4d}: {dt:7.2f} s, {dt/b:.3f} s per column  (CPU {tc/k:.2f} s per column here)')


if __name__=='__main__':
    main()
