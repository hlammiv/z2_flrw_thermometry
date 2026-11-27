"""Merge completed large_thermal.py runs that sample the same target.

    python merge_records.py --out MERGED_DIR RUN_DIR [RUN_DIR ...]

Runs are combined only if every setting that defines the target agrees:
lattice, couplings, temperature, history, detector, basis, Euclidean slices,
real-time steps, shots, burn-in, thinning and retained draws per chain. Seeds
must differ. Chains and TPQ vectors are concatenated as independent units and
all summaries are recomputed from the retained records; published point
estimates are never averaged.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from large_thermal import identity,full_config,summarize_stage,clean,MERGE_FREE
from thermal_estimators import chain_diagnostics


def load(run_dir):
    found=sorted(Path(run_dir).glob('large_thermal_*x*_records.npz'))
    if len(found)!=1:raise SystemExit(f'{run_dir}: expected one records file, found {len(found)}')
    stem=str(found[0])[:-len('_records.npz')]
    return stem,json.loads(Path(stem+'.json').read_text()),dict(np.load(found[0]))


def merge(run_dirs,out_dir,bootstrap=None):
    runs=[load(d) for d in run_dirs]
    if len(runs)<2:raise SystemExit('need at least two runs')
    target=identity(runs[0][1]['config'],MERGE_FREE)
    for stem,meta,_ in runs[1:]:
        other=identity(meta['config'],MERGE_FREE)
        if other!=target:
            diff={k:(target[k],other[k]) for k in target if target[k]!=other[k]}
            raise SystemExit(f'{stem}: incompatible configuration (first run, this run): {diff}')
    seeds=[full_config(m['config'])['seed'] for _,m,_ in runs]
    if len(set(seeds))!=len(seeds):raise SystemExit(f'duplicate seeds {seeds}: runs are not independent')
    keys=set(runs[0][2])
    if any(set(r[2])!=keys for r in runs):raise SystemExit('runs hold different record arrays')
    # boundary_pairs and EPoQ arrays are (draw, chain, ...); TPQ arrays are (vector, ...).
    stored={k:np.concatenate([r[2][k] for r in runs],axis=0 if k.startswith('TPQ') else 1) for k in sorted(keys)}
    cfg=full_config(runs[0][1]['config']);bootstrap=bootstrap or cfg['bootstrap']
    pairs=stored['boundary_pairs'];matching=pairs[...,0]==pairs[...,1]
    out=dict(merged_from=[dict(path=s,seed=full_config(m['config'])['seed'],chains=full_config(m['config'])['chains'],
                               tpq=full_config(m['config'])['tpq'],wall_seconds=m['wall_seconds']) for s,m,_ in runs],
        target=target,bootstrap=bootstrap,geometry=runs[0][1]['geometry'],
        rows=[summarize_stage(stored,dt,cfg['gap'],bootstrap,min(seeds)) for dt in cfg['steps']],
        spatial_observables=runs[0][1]['spatial_observables'],
        matching_endpoints=int(matching.sum()),sampled_pairs=int(matching.size),
        matching_chain_diagnostics=chain_diagnostics(matching),
        wall_seconds=float(sum(m['wall_seconds'] for _,m,_ in runs)),
        caveats=runs[0][1]['caveats']+['Merged summary; wall_seconds is the sum over runs, not elapsed time.'])
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    stem=out_dir/(Path(runs[0][0]).name+'_merged')
    if stem.with_suffix('.json').exists():raise SystemExit(f'{stem}.json exists; choose a new --out')
    stem.with_suffix('.json').write_text(json.dumps(clean(out),indent=2)+'\n')
    np.savez_compressed(str(stem)+'_records.npz',**stored)
    print('merged',len(runs),'runs:',out['sampled_pairs'],'pairs,',out['matching_endpoints'],'matching ->',stem)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('runs',nargs='+');ap.add_argument('--out',required=True)
    ap.add_argument('--bootstrap',type=int,default=None)
    a=ap.parse_args();merge(a.runs,a.out,a.bootstrap)
