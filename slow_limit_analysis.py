"""Slow-limit and null-scan analyses, regenerated reproducibly in one script.

Purpose
  Every analysis below was previously run only as ad-hoc inline code. This
  script reproduces each one with the same physics (same parameters, same
  definitions, real-time step dt=.04 unless stated) and writes one JSON file
  per analysis plus tables.md with markdown tables.

  level_populations   (A) eigenbasis populations/coherences after a history
  plateau_vs_size     (B) distance to energy-matched Gibbs vs patch size
  slow_limit_vs_gibbs (C) adiabatic (slow-limit) state vs energy-matched Gibbs
  null_scan_tables    (D) summary tables of existing evolving_null scans
  matched_endpoint    (E) histories with matched endpoint a and H, dt check
  detector_stopped    (F) detector on a static background after the history
  detector_expanding  (G) detector during expansion vs the adiabatic null
  thermal_tables      (H) EPoQ_exact vs TPQ_exact tables from existing files

Run (from research/ so imports resolve):
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 nice -n 19 python3 slow_limit_analysis.py
  ... --only matched_endpoint detector_stopped   (or letters: --only E F)
  ... --outdir DIR   (default ../results/local_20261119/slow_limit_analysis)
tables.md is rebuilt from every analysis JSON present in the output directory.

Caveats
  - Exact dense ensembles on 3x3 and 2x2 open patches only (d=512, 16); no
    sampling error, and no statement about larger patches.
  - Detector quantities from response_operators are leading order in the
    coupling (P/lambda^2); order-lambda^4 corrections are absent.
  - One real-time step dt=.04 throughout, except the dt=.02 step check in
    matched_endpoint.
  - The adiabatic state (Model.adiabatic) carries Gibbs weights level by level
    in ascending order; it ignores level crossings and is not thermal.
  - Energy-matched temperatures are diagnostics of the simulated state.
  - null_scan_tables and thermal_tables only summarise existing result files.
"""
import argparse
import itertools
import json
import time
from pathlib import Path
import numpy as np
from evolving_null import Model,time_at,HISTORY,response_operators,readout
from thermal_estimators import evolve
from cosmology_scan import thermodynamics,scale
from square_probe import Patch

HERE=Path(__file__).resolve().parent
RESULTS=HERE.parent/'results'
DEFAULT_OUT=HERE/'../results/local_20261119/slow_limit_analysis'
JE,JB,T0,DT=.35,2.,1.8,.04
GAPS=[1.,2.8,4.]
HIST_ORDER=['dark_energy','matter','radiation']
_models={}


def model(size):
    if size not in _models:_models[size]=Model(size,JE,JB)
    return _models[size]


def td(a,b):
    return float(.5*np.abs(np.linalg.eigvalsh(a-b)).sum())


def expect(p,r,o):
    return float(np.trace(r@p.pauli(np.eye(p.d,dtype=complex),*o[1:])).real)


def evolved_state(m,t1,h0,q,dt=DT):
    p=m.p;rho0=m.gibbs(1.,T0)
    u=evolve(p,np.eye(p.d,dtype=complex),0,t1,h0,q,dt);return u@rho0@u.conj().T


def population_stats(m,a_c,rho):
    e,v=m.spectrum(a_c);e0=m.spectrum(1.)[0];r=v.conj().T@rho@v;pop=np.diag(r).real
    coh=1-np.sum(pop**2)/np.sum(np.abs(r)**2);T=m.energy_temperature(a_c,rho)
    g=thermodynamics(e,T)[0];w0=thermodynamics(e0,T0)[0]
    return dict(coherence=float(coh),td_gibbs_energy=td(rho,m.gibbs(a_c,T)),
        pop_vs_gibbs_energy=float(.5*np.abs(pop-g).sum()),pop_vs_initial=float(.5*np.abs(pop-w0).sum()),T_energy=T)


# ---------------------------------------------------------------- A
def level_populations():
    m=model(3);a_c=2.;rows=[]
    for h in ['matter','dark_energy']:
        q=HISTORY[h]
        for h0 in [.8,.2,.05,.0125]:
            rho=evolved_state(m,time_at(a_c,h0,q),h0,q)
            rows.append(dict(history=h,h0=h0,**population_stats(m,a_c,rho)))
    return dict(size=3,a_centre=a_c,dt=DT,rows=rows)


def render_level_populations(d):
    return md(['history','h0','coherence','TD(rho,Gibbs_E)','pop vs Gibbs_E','pop vs initial','T_E'],
        [[r['history'],r['h0'],f4(r['coherence']),f4(r['td_gibbs_energy']),f4(r['pop_vs_gibbs_energy']),
          f4(r['pop_vs_initial']),f3(r['T_energy'])] for r in d['rows']])


# ---------------------------------------------------------------- B
def plateau_vs_size():
    rows=[];h0=.05;q=HISTORY['matter']
    for size in [2,3]:
        m=model(size);e0=m.spectrum(1.)[0];w0=thermodynamics(e0,T0)[0]
        for a_c in [1.5,2.,2.5]:
            rho=evolved_state(m,time_at(a_c,h0,q),h0,q)
            e,v=m.spectrum(a_c);ad=(v*w0)@v.conj().T;Ta=m.energy_temperature(a_c,ad)
            ideal=float(.5*np.abs(w0-thermodynamics(e,Ta)[0]).sum())
            rows.append(dict(size=size,a_centre=a_c,ideal=ideal,T_adiabatic=Ta,**population_stats(m,a_c,rho)))
    return dict(history='matter',h0=h0,dt=DT,rows=rows)


def render_plateau_vs_size(d):
    return md(['size','a_c','coherence','TD(rho,Gibbs_E)','pop vs Gibbs_E','pop vs initial','T_E','ideal'],
        [[r['size'],r['a_centre'],f4(r['coherence']),f4(r['td_gibbs_energy']),f4(r['pop_vs_gibbs_energy']),
          f4(r['pop_vs_initial']),f3(r['T_energy']),f4(r['ideal'])] for r in d['rows']])


# ---------------------------------------------------------------- C
def slow_limit_vs_gibbs():
    out=[]
    for size in [2,3]:
        m=model(size);p=m.p;e0=m.spectrum(1.)[0];w0=thermodynamics(e0,T0)[0]
        for a in [1.5,2.,2.5]:
            e,v=m.spectrum(a);ad=m.adiabatic(a,T0);T=m.energy_temperature(a,ad);g=m.gibbs(a,T)
            dg=np.array([np.sum(v.conj()*p.pauli(v,*o[1:]),axis=0).real for o in p.observables])
            oa=dg@w0;og=dg@thermodynamics(e,T)[0]
            pa=Patch(size,size,je=JE,jb=JB/a**2);det=[]
            for tau in [2.,4.,8.]:
                ops=response_operators(pa,0.,tau,0.,1.5,DT,GAPS,p.probes)[0]
                for (probe,gap),k in ops.items():
                    A=readout(ad,k,gap);G=readout(g,k,gap)
                    det.append(dict(tau=tau,probe=probe,gap=gap,adiabatic=A,gibbs=G,**rel(A,G)))
            out.append(dict(size=size,a=a,T_energy=T,td_adiabatic_gibbs=td(ad,g),
                observables=[o[0] for o in p.observables],adiabatic_obs=oa.tolist(),gibbs_obs=og.tolist(),detector=det))
    return dict(dt=DT,gaps=GAPS,cases=out)


def render_slow_limit_vs_gibbs(d):
    names=d['cases'][0]['observables']
    s=md(['size','a','T_E','TD(ad,Gibbs_E)']+[f'{n} ad/gibbs' for n in names],
        [[c['size'],c['a'],f3(c['T_energy']),f4(c['td_adiabatic_gibbs'])]+
         [f"{x:.4f} / {y:.4f}" for x,y in zip(c['adiabatic_obs'],c['gibbs_obs'])] for c in d['cases']])
    rows=[[c['size'],c['a'],r['probe'],r['gap'],r['tau'],sg(r['dP_up']),sg(r['dP_down']),sg(r['dbeta'],4)]
          for c in d['cases'] for r in c['detector']]
    return s+'\n\nStatic detector (jb/a^2), adiabatic vs energy-matched Gibbs: P ratio-1 and beta difference.\n\n'+\
        md(['size','a','probe','gap','tau','dP_up','dP_down','dbeta'],rows)


# ---------------------------------------------------------------- D
NULL_FILES={'lenore_20261117':('lenore_20261117/evolving_null_3x3_20261117','max'),
            'local_20261118_adiabatic':('local_20261118/evolving_null_3x3_adiabatic','p90')}
BINS=[0,.05,.1,.2,.5,1,np.inf]


def dp(c,n):
    if c.get(n) is None or c.get('actual') is None:return None
    return max(abs(c['actual'][k]/c[n][k]-1) for k in ['P_up_per_coupling2','P_down_per_coupling2'])


def null_scan_tables():
    out={}
    for label,(rel_dir,spread) in NULL_FILES.items():
        cells=[];static=[]
        for h in HIST_ORDER:
            for c in json.loads((RESULTS/rel_dir/h/'evolving_null_3x3.json').read_text())['cells']:
                (static if c['history']=='static' else cells).append(c)
        nulls=[n for n in ['frozen','drift_energy','drift_isentropic','adiabatic'] if n in cells[0]]
        sfun=(lambda x:float(np.max(x))) if spread=='max' else (lambda x:float(np.percentile(x,90)))
        def summary(sel):
            res={}
            for n in nulls:
                x=[v for v in (dp(c,n) for c in sel) if v is not None]
                res[n]=dict(median=float(np.median(x)) if x else None,spread=sfun(x) if x else None,count=len(x))
            return res
        by_h0=[dict(h0=h0,**{'nulls':summary([c for c in cells if c['h0']==h0])}) for h0 in sorted({c['h0'] for c in cells})]
        by_bin=[]
        for lo,hi in zip(BINS[:-1],BINS[1:]):
            sel=[c for c in cells if lo<=c['hubble_times_duration']<hi]
            if sel:by_bin.append(dict(lo=lo,hi=None if np.isinf(hi) else hi,nulls=summary(sel)))
        by_ppd=[]
        for probe,gap,tau in itertools.product(['plaquette','electric'],GAPS,[1.,2.,4.,8.]):
            sel=[c for c in cells if c['probe']==probe and c['gap']==gap and c['duration']==tau]
            if sel:by_ppd.append(dict(probe=probe,gap=gap,duration=tau,
                nulls={n:v['median'] for n,v in summary(sel).items()}))
        hist_h0=[]
        if 'adiabatic' in nulls:
            for h in HIST_ORDER:
                for h0 in sorted({c['h0'] for c in cells}):
                    x=[dp(c,'adiabatic') for c in cells if c['history']==h and c['h0']==h0 and c['probe']=='plaquette' and c['gap']==2.8]
                    x=[v for v in x if v is not None]
                    if x:hist_h0.append(dict(history=h,h0=h0,median=float(np.median(x)),count=len(x)))
        ref=[]
        for c in cells:
            if c['history']=='matter' and c['h0']==.2 and c['a_centre']==2. and c['probe']=='plaquette' and c['gap']==2.8:
                ref.append(dict(duration=c['duration'],hubble_times_duration=c['hubble_times_duration'],
                    **{n:(None if c.get(n) is None else c[n]['beta_operational']) for n in ['actual']+nulls}))
        ref.sort(key=lambda r:r['duration'])
        seen=set();st=[]
        for c in static:
            key=(c['probe'],c['gap'],c['duration'])
            if key in seen:continue
            seen.add(key);st.append(dict(probe=c['probe'],gap=c['gap'],duration=c['duration'],
                beta_actual=c['actual']['beta_operational'],P_up=c['actual']['P_up_per_coupling2'],P_down=c['actual']['P_down_per_coupling2']))
        st.sort(key=lambda r:(r['probe'],r['gap'],r['duration']))
        out[label]=dict(source=str(Path('results')/rel_dir),spread=spread,nulls=nulls,cell_count=len(cells),
            by_h0=by_h0,by_hubble_times_duration=by_bin,by_probe_gap_duration=by_ppd,
            history_h0_adiabatic_plaquette_gap2p8=hist_h0,reference_case_matter_h0p2_a2_plaquette_gap2p8=ref,
            static=st,prepared_beta=1/T0)
    return dict(metric='dp = max over P_up,P_down of |actual/null-1|; static cells dropped',files=out)


def render_null_scan_tables(d):
    s=[d['metric']]
    for label,f in d['files'].items():
        nulls=f['nulls'];sp=f['spread'];s.append(f"\n### {label} ({f['source']}, {f['cell_count']} cells; median/{sp})\n")
        cell=lambda v:f"{f3(v['median'])}/{f3(v['spread'])}"
        s.append('By h0:\n\n'+md(['h0']+nulls,[[r['h0']]+[cell(r['nulls'][n]) for n in nulls] for r in f['by_h0']]))
        s.append('\nBy H*duration:\n\n'+md(['H*tau']+nulls,[[f"[{r['lo']},{'inf' if r['hi'] is None else r['hi']})"]+
            [cell(r['nulls'][n]) for n in nulls] for r in f['by_hubble_times_duration']]))
        s.append('\nMedians by probe x gap x duration:\n\n'+md(['probe','gap','tau']+nulls,
            [[r['probe'],r['gap'],r['duration']]+[f3(r['nulls'][n]) for n in nulls] for r in f['by_probe_gap_duration']]))
        if f['history_h0_adiabatic_plaquette_gap2p8']:
            h0s=sorted({r['h0'] for r in f['history_h0_adiabatic_plaquette_gap2p8']})
            lookup={(r['history'],r['h0']):r['median'] for r in f['history_h0_adiabatic_plaquette_gap2p8']}
            s.append('\nMedian dp vs adiabatic, plaquette gap 2.8:\n\n'+md(['history']+[f'h0={h}' for h in h0s],
                [[h]+[f3(lookup.get((h,x))) for x in h0s] for h in HIST_ORDER]))
        s.append('\nReference case matter h0=.2 a_c=2 plaquette gap 2.8, beta_operational:\n\n'+md(['tau','H*tau','actual']+nulls,
            [[r['duration'],f3(r['hubble_times_duration']),f4(r['actual'])]+[f4(r[n]) for n in nulls]
             for r in f['reference_case_matter_h0p2_a2_plaquette_gap2p8']]))
        taus=sorted({r['duration'] for r in f['static']})
        lk={(r['probe'],r['gap'],r['duration']):r['beta_actual'] for r in f['static']}
        s.append(f"\nStatic cells beta_operational (prepared 1/T={f['prepared_beta']:.4f}):\n\n"+md(['probe','gap']+[f'tau={t}' for t in taus],
            [[pr,g]+[f4(lk.get((pr,g,t))) for t in taus] for pr in ['plaquette','electric'] for g in GAPS]))
    return '\n'.join(s)


# ---------------------------------------------------------------- E
_matched={}


def matched_state(H,h,a=2.,dt=DT):
    key=(H,h,a,dt)
    if key not in _matched:
        m=model(3);q=HISTORY[h];h0=H*a**q;_matched[key]=evolved_state(m,time_at(a,h0,q),h0,q,dt)
    return _matched[key]


def matched_endpoint():
    m=model(3);p=m.p;a=2.;ad=m.adiabatic(a,T0);names=[o[0] for o in p.observables]
    rows=[]
    for H in [.025,.1,.4]:
        st={h:matched_state(H,h,a) for h in HIST_ORDER}
        rows.append(dict(H=H,td_adiabatic={h:td(st[h],ad) for h in HIST_ORDER},
            pairwise={f'{x}-{y}':td(st[x],st[y]) for x,y in itertools.combinations(HIST_ORDER,2)},
            obs_diff={h:[expect(p,st[h],o)-expect(p,ad,o) for o in p.observables] for h in HIST_ORDER}))
    plaq,yc=p.observables[0],p.observables[3];step=[]
    for H in [.025,.1]:
        for h in HIST_ORDER:
            vals={}
            for dt in [.04,.02]:
                s=matched_state(H,h,a,dt)
                vals[str(dt)]=dict(td_adiabatic=td(s,ad),plaquette_diff=expect(p,s,plaq)-expect(p,ad,plaq),Y_center=expect(p,s,yc))
            step.append(dict(H=H,history=h,**vals,max_abs_change=max(abs(vals['0.04'][k]-vals['0.02'][k]) for k in vals['0.04'])))
    return dict(size=3,a=a,observables=names,adiabatic_obs=[expect(p,ad,o) for o in p.observables],rows=rows,step_check=step)


def render_matched_endpoint(d):
    s=md(['H']+[f'TD({h},ad)' for h in HIST_ORDER]+list(d['rows'][0]['pairwise']),
        [[r['H']]+[f4(r['td_adiabatic'][h]) for h in HIST_ORDER]+[f4(v) for v in r['pairwise'].values()] for r in d['rows']])
    s+='\n\nObservable differences E(state)-E(adiabatic):\n\n'+md(['H','history']+d['observables'],
        [[r['H'],h]+[sg(x,4) for x in r['obs_diff'][h]] for r in d['rows'] for h in HIST_ORDER])
    s+='\n\nStep check dt .04 vs .02:\n\n'+md(['H','history','TD .04','TD .02','plaq diff .04','plaq diff .02','Y .04','Y .02','max |change|'],
        [[r['H'],r['history'],f4(r['0.04']['td_adiabatic']),f4(r['0.02']['td_adiabatic']),sg(r['0.04']['plaquette_diff'],4),
          sg(r['0.02']['plaquette_diff'],4),sg(r['0.04']['Y_center'],4),sg(r['0.02']['Y_center'],4),f"{r['max_abs_change']:.1e}"] for r in d['step_check']])
    return s


# ---------------------------------------------------------------- F
def detector_stopped():
    m=model(3);p=m.p;a=2.;H=.1;ad=m.adiabatic(a,T0)
    probes=p.probes+[('Y_center',1<<p.center,1<<p.center)]
    pa=Patch(3,3,je=JE,jb=JB/a**2);st={h:matched_state(H,h,a) for h in HIST_ORDER};rows=[]
    for tau in [1.,2.,4.]:
        ops=response_operators(pa,0.,tau,0.,1.5,DT,GAPS,probes)[0]
        for (probe,gap),k in ops.items():
            A=readout(ad,k,gap)
            rows.append(dict(tau=tau,probe=probe,gap=gap,adiabatic=A,
                **{h:dict(readout=(R:=readout(st[h],k,gap)),**rel(R,A)) for h in HIST_ORDER}))
    return dict(size=3,a=a,H=H,dt=DT,rows=rows)


def render_detector(d,keys):
    return md(keys+[f'dP_up {h[:2]}' for h in HIST_ORDER]+[f'dP_down {h[:2]}' for h in HIST_ORDER],
        [[r[k] for k in keys]+[sg(r[h]['dP_up']) for h in HIST_ORDER]+[sg(r[h]['dP_down']) for h in HIST_ORDER] for r in d['rows']])


def render_detector_stopped(d):
    return 'Relative change vs readout of the adiabatic state (static detector after the history).\n\n'+render_detector(d,['tau','probe','gap'])


# ---------------------------------------------------------------- G
def detector_expanding():
    m=model(3);p=m.p;a=2.;rows=[]
    for H in [.025,.1]:
        for tau in [2.,4.]:
            res={}
            for h in HIST_ORDER:
                q=HISTORY[h];h0=H*a**q;tc=time_at(a,h0,q);t0=tc-tau/2;a0=float(scale(t0,h0,q))
                rho=evolved_state(m,t0,h0,q);ad=m.adiabatic(a0,T0)
                ops=response_operators(p,t0,t0+tau,h0,q,DT,GAPS,p.probes)[0]
                res[h]=dict(a_start=a0,ops={key:(readout(rho,k,key[1]),readout(ad,k,key[1])) for key,k in ops.items()})
            for key in res[HIST_ORDER[0]]['ops']:
                row=dict(H=H,tau=tau,probe=key[0],gap=key[1])
                for h in HIST_ORDER:
                    R,A=res[h]['ops'][key];row[h]=dict(a_start=res[h]['a_start'],actual=R,adiabatic=A,**rel(R,A))
                rows.append(row)
    return dict(size=3,a_centre=a,dt=DT,rows=rows)


def render_detector_expanding(d):
    return 'Relative change vs the adiabatic null at the window start, same expanding window.\n\n'+render_detector(d,['H','tau','probe','gap'])


# ---------------------------------------------------------------- H
def thermal_tables():
    files={f'3x3 slices{s}':f'local_20261118/slice_control_3x3/slices{s}/large_thermal_3x3_magnetic.json' for s in [8,16,32]}
    files['4x4 merged']='lenore_20261117/statistics_4x4_magnetic_20261118/merged/large_thermal_4x4_magnetic_merged.json'
    out=[]
    for label,f in files.items():
        d=json.loads((RESULTS/f).read_text());r=d['rows'][0];E,T=r['EPoQ_exact'],r['TPQ_exact'];metrics=[]
        for i,n in enumerate(E['names']):
            se=np.hypot(E['standard_error'][i],T['standard_error'][i])
            metrics.append(dict(name=n,epoq=E['estimate'][i],epoq_se=E['standard_error'][i],tpq=T['estimate'][i],
                tpq_se=T['standard_error'][i],z=float((E['estimate'][i]-T['estimate'][i])/se)))
        out.append(dict(label=label,source=str(Path('results')/f),matching_endpoints=d['matching_endpoints'],
            sampled_pairs=d['sampled_pairs'],metrics=metrics))
    return dict(rows=out)


def render_thermal_tables(d):
    return md(['run','metric','EPoQ_exact','TPQ_exact','z','matching / pairs'],
        [[r['label'],m['name'],pm(m['epoq'],m['epoq_se']),pm(m['tpq'],m['tpq_se']),f"{m['z']:+.2f}",
          f"{r['matching_endpoints']}/{r['sampled_pairs']}"] for r in d['rows'] for m in r['metrics']])


# ---------------------------------------------------------------- helpers
def rel(R,A):
    return dict(dP_up=R['P_up_per_coupling2']/A['P_up_per_coupling2']-1,dP_down=R['P_down_per_coupling2']/A['P_down_per_coupling2']-1,
        dbeta=R['beta_operational']-A['beta_operational'])


def f3(x):return '' if x is None else f'{x:.3f}'
def f4(x):return '' if x is None else f'{x:.4f}'
def sg(x,n=3):return '' if x is None else f'{x:+.{n}f}'


def pm(x,e):
    """x(e) with two significant digits of the error."""
    if not e or not np.isfinite(e):return f'{x:.4g}'
    k=max(0,int(-np.floor(np.log10(e)))+1);return f'{x:.{k}f}({int(round(e*10**k))})'


def md(headers,rows):
    lines=['| '+' | '.join(map(str,headers))+' |','|'+'---|'*len(headers)]
    return '\n'.join(lines+['| '+' | '.join(map(str,r))+' |' for r in rows])


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


ANALYSES={'level_populations':('A',level_populations,render_level_populations),
    'plateau_vs_size':('B',plateau_vs_size,render_plateau_vs_size),
    'slow_limit_vs_gibbs':('C',slow_limit_vs_gibbs,render_slow_limit_vs_gibbs),
    'null_scan_tables':('D',null_scan_tables,render_null_scan_tables),
    'matched_endpoint':('E',matched_endpoint,render_matched_endpoint),
    'detector_stopped':('F',detector_stopped,render_detector_stopped),
    'detector_expanding':('G',detector_expanding,render_detector_expanding),
    'thermal_tables':('H',thermal_tables,render_thermal_tables)}


def write_tables(outdir):
    parts=['# Slow-limit analysis tables\n','Generated by research/slow_limit_analysis.py from the JSON files in this directory.\n']
    for name,(letter,_,render) in ANALYSES.items():
        path=outdir/f'{name}.json'
        if path.exists():
            d=json.loads(path.read_text())
            parts.append(f"## {letter}. {name}\n\n_wall {d.get('wall_seconds',0):.1f} s_\n\n{render(d)}\n")
    (outdir/'tables.md').write_text('\n'.join(parts))


def main():
    ap=argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--outdir',default=str(DEFAULT_OUT))
    ap.add_argument('--only',nargs='+',help='analysis names or letters A-H')
    args=ap.parse_args();outdir=Path(args.outdir).resolve();outdir.mkdir(parents=True,exist_ok=True)
    letters={v[0]:k for k,v in ANALYSES.items()};chosen=list(ANALYSES)
    if args.only:
        chosen=[letters.get(x.upper(),x) for x in args.only]
        bad=[x for x in chosen if x not in ANALYSES]
        if bad:ap.error(f'unknown analyses {bad}; choose from {list(ANALYSES)} or {sorted(letters)}')
    started=time.perf_counter()
    for name in chosen:
        t=time.perf_counter();d=ANALYSES[name][1]()
        d=dict(analysis=name,**d,wall_seconds=time.perf_counter()-t,dt_default=DT,
            caveats=__doc__.split('Caveats\n')[1].strip().split('\n'))
        (outdir/f'{name}.json').write_text(json.dumps(clean(d),indent=1)+'\n')
        print(f'{name}: {d["wall_seconds"]:.1f} s',flush=True)
    write_tables(outdir);print(f'saved {outdir} total {time.perf_counter()-started:.1f} s',flush=True)


if __name__=='__main__':
    main()
