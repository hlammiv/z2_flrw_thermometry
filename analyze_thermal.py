"""Recompute inference/plots from saved records without repeating evolution."""
import json
from pathlib import Path
import numpy as np
from thermal_estimators import summarize
from compare_thermal import plot

ROOT=Path(__file__).resolve().parent

def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def run():
    path=ROOT/'thermal_comparison_3x3'
    d=json.loads(path.with_suffix('.json').read_text());a=np.load(str(path)+'_records.npz')
    cfg=d['config']
    for row in d['rows']:
        for key in row['estimators']:
            row['estimators'][key]=summarize(a[f'{row["H0"]}_{key}'],2.8,cfg['bootstrap'],cfg['seed'])
    for row in d['euclidean']:
        records=a[f'path_M{row["slices"]}']
        row['summary']=summarize(records.mean(axis=0),2.8,cfg['bootstrap'],cfg['seed'])
        row['halves']=[summarize(part.mean(axis=0),2.8,cfg['bootstrap'],cfg['seed']) for part in np.array_split(records,2)]
    if 'coverage' in d:
        d['legacy_coverage_before_per_metric_interval_fix']=d.pop('coverage')
    d['coverage_note']='Use thermal_coverage_3x3.json for current inference calibration; legacy pilot discarded all metrics when beta was unresolved.'
    d['measurement_cost']={'EPoQ_iid_max_circuit_shots_per_history':cfg['pairs']*4*cfg['shots'],
        'TPQ_circuit_shots_per_history':cfg['tpq']*2*cfg['shots'],
        'note':'Counts omit state-preparation complexity; diagonal EPoQ samples only need one sign. Unequal budgets.'}
    path.with_suffix('.json').write_text(json.dumps(clean(d),indent=2)+'\n');plot(d,path)
    path=ROOT/'large_thermal_4x4';d=json.loads(path.with_suffix('.json').read_text());a=np.load(str(path)+'_records.npz')
    cfg=d['config']
    for row in d['rows']:
        for key in ['TPQ','TPQ_exact','EPoQ','EPoQ_exact']:
            rec=a[f'{key}_dt{row["dt"]}']
            if key.startswith('EPoQ'):rec=rec.mean(axis=0)
            row[key]=summarize(rec,2.8,cfg['bootstrap'],cfg['seed'])
    # Same initial random samples across all dt; exact circuit probabilities
    # give numerical differences without additional artificial shot noise.
    exacts=np.array([r['TPQ_exact']['estimate'] for r in d['rows']])
    d['TPQ_step_shifts_from_finest']=(exacts[:-1]-exacts[-1]).tolist()
    rng=np.random.default_rng(cfg['seed']);names=d['spatial_observables']
    means=[]
    for row in d['rows']:
        dt=row['dt'];sp=a[f'TPQ_spatial_dt{dt}'];norm=a[f'TPQ_exact_dt{dt}'][:,0]
        means.append(sp.sum(axis=0)/norm.sum())
    boot=[]
    for _ in range(cfg['bootstrap']):
        ix=rng.integers(len(norm),size=len(norm));boot.append(sp[ix].sum(axis=0)/norm[ix].sum())
    ci=np.quantile(boot,[.025,.975],axis=0)
    d['spatial_summary']=dict(names=names,dt_values=[r['dt'] for r in d['rows']],means=np.array(means).tolist(),
        finest_ci95=ci.tolist(),note='Unprobed TPQ percentile-bootstrap sampling intervals; finite-size spatial data, not a thermalization test without an equilibrium baseline.')
    path.with_suffix('.json').write_text(json.dumps(clean(d),indent=2)+'\n')
    plot_large(d,path)

def plot_large(d,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    row=d['rows'][-1]
    for ax,j in zip(axs[:2],[2,3]):
        s=row['TPQ'];ci=np.array(s['ci95'])[:,j];ax.vlines(0,*ci,color='tab:blue');ax.plot(0,s['estimate'][j],'o',color='tab:blue')
        vals=[r['TPQ_exact']['estimate'][j] for r in d['rows']]
        ax.fill_between([-.25,.25],min(vals),max(vals),color='gray',alpha=.5,label='dt refinement, exact readout')
        ax.text(1,.5,'EPoQ unresolved\n0 matching endpoints / 64 pairs',ha='center',va='center',transform=ax.get_xaxis_transform(),fontsize=8)
        ax.set_xticks([0,1],['TPQ','EPoQ']);ax.set_xlim(-.5,1.5);ax.grid(alpha=.2)
    axs[0].set_ylabel('Joint Wilson loop, nominal 95% interval');axs[1].set_ylabel('Operational β, nominal 95% interval')
    ss=d['spatial_summary'];indices=[i for i,name in enumerate(ss['names']) if name.startswith('Wilson')]
    means=np.array(ss['means']);ci=np.array(ss['finest_ci95'])
    for x,j in enumerate(indices):
        axs[2].vlines(x,ci[0,j],ci[1,j],color='tab:blue');axs[2].plot(x,means[-1,j],'o',color='tab:blue')
        axs[2].fill_between([x-.25,x+.25],means[:,j].min(),means[:,j].max(),color='gray',alpha=.5)
    axs[2].set_xticks(range(len(indices)),[ss['names'][j].replace('Wilson_','') for j in indices])
    axs[2].set_xlabel('Loop area');axs[2].set_ylabel('Unprobed Wilson expectation');axs[2].grid(alpha=.2)
    fig.suptitle('4×4 feasibility pilot: 32 TPQ vectors; 16 EPoQ chains × 4 retained pairs\nStatistical intervals are exploratory; shaded numerical shifts are not complete systematic bounds')
    fig.savefig(path.with_suffix('.png'),dpi=180);fig.savefig(path.with_suffix('.pdf'));plt.close(fig)

if __name__=='__main__':run()
