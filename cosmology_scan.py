"""Exact Gibbs ensemble on 3x3 Z2 patch under prescribed 3+1 FLRW histories.

This is a 2+1 gauge analogue with externally imposed a(t), not 3+1 QCD.
Run: OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/qc-mpl python3 research/cosmology_scan.py
"""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import brentq,minimize_scalar
from square_probe import Patch

ROOT=Path(__file__).resolve().parent
T0=1.8
GRID=np.geomspace(1,3,33)
HISTORIES={'radiation':2.,'matter':1.5,'dark_energy':0.}
RATES=[.05,.2,.8]

def cosmic_time(a,h0,q):
    return np.log(a)/h0 if q==0 else (a**q-1)/(q*h0)

def scale(t,h0,q):
    return np.exp(h0*t) if q==0 else (1+q*h0*t)**(1/q)

def thermodynamics(e,t):
    p=np.exp(-(e-e.min())/t);p/=p.sum()
    en=p@e;s=-p@np.log(np.maximum(p,1e-300))
    cv=(p@e**2-en*en)/t**2
    return p,float(en),float(s),float(cv)

def evolve(p,state,t0,t1,h0,q,dt):
    n=int(np.ceil((t1-t0)/dt))
    if n==0:return state
    step=(t1-t0)/n;phase=np.exp(-.5j*step*p.electric)[:,None]
    for k in range(n):
        a=scale(t0+(k+.5)*step,h0,q)
        state=phase*p.magnetic(phase*state,step*p.jb/a**2)
    return state

def equilibrium(p):
    base=p.dense_h();he=np.diag(p.electric);hb=base-he
    e0,v0=np.linalg.eigh(base);pop,_,s0,_=thermodynamics(e0,T0)
    initial=v0*np.sqrt(pop)
    refs=[]
    for a in GRID:
        e,v=np.linalg.eigh(he+hb/a**2)
        diagonals=np.array([np.sum(v.conj()*p.pauli(v,*o[1:]),axis=0).real for o in p.observables])
        # Heat capacity maximum is a finite-size spectral crossover, not a phase boundary.
        opt=minimize_scalar(lambda logt:-thermodynamics(e,np.exp(logt))[3],bounds=(np.log(.08),np.log(8)),method='bounded')
        peak=np.exp(opt.x)
        iso=brentq(lambda t:thermodynamics(e,t)[2]-s0,.03,20.)
        refs.append(dict(a=float(a),e=e,diagonals=diagonals,peak_temperature=float(peak),
                         iso_temperature=float(iso),iso_observables=diagonals@thermodynamics(e,iso)[0]))
    return initial,s0,refs

def analyze(p,state,ref,s0):
    a=ref['a'];hs=p.h_action(np.log(a),state,1.) # exp(-2 log a) = a^-2
    en=float(np.vdot(state,hs).real)
    e=ref['e'];temp=brentq(lambda t:thermodynamics(e,t)[1]-en,.03,30.)
    weights,_,seq,_=thermodynamics(e,temp)
    obs=np.array([p.expectation(state,o) for o in p.observables]);eq=ref['diagonals']@weights
    return dict(a=a,energy=en,temperature_energy_matched=float(temp),
                relative_entropy_to_gibbs=float(max(0,seq-s0)),
                observables=obs.tolist(),equilibrium_observables=eq.tolist(),
                observable_residual=(obs-eq).tolist(),
                normalized_cooling=float(a*temp/T0),
                excess_over_isentrope=float(temp/ref['iso_temperature']-1))

def run():
    p=Patch(3,3,jb=2.);geometry=p.validate_geometry();initial,s0,refs=equilibrium(p)
    print('Equilibrium reference ready',flush=True)
    runs=[]
    for history,q in HISTORIES.items():
        for h0 in RATES:
            state=initial.copy();previous=0.;rows=[]
            for ref in refs:
                t=cosmic_time(ref['a'],h0,q)
                state=evolve(p,state,previous,t,h0,q,.04);previous=t
                row=analyze(p,state,ref,s0);row['time']=float(t);rows.append(row)
            runs.append(dict(history=history,q=q,H0=h0,rows=rows,norm_error=float(abs(np.vdot(state,state).real-1))))
            print(history,h0,'max observable residual',np.max(np.abs([r['observable_residual'] for r in rows])),flush=True)
    # Step-refinement evidence for each history at intermediate/fast rates, final state only.
    refinement=[]
    for history,q in HISTORIES.items():
        for h0 in [.2,.8]:
            end=cosmic_time(3,h0,q)
            fine=evolve(p,initial.copy(),0,end,h0,q,.02)
            result=analyze(p,fine,refs[-1],s0)
            coarse=next(r['rows'][-1] for r in runs if r['history']==history and r['H0']==h0)
            refinement.append(dict(history=history,H0=h0,
                observable_differences=(np.array(coarse['observables'])-result['observables']).tolist(),
                temperature_difference=coarse['temperature_energy_matched']-result['temperature_energy_matched']))
    # Entropy conservation checked independently from singular values on final fine ensemble.
    pops=np.linalg.svd(fine,compute_uv=False)**2
    entropy_final=-pops@np.log(np.maximum(pops,1e-300))
    assert abs(entropy_final-s0)<1e-8
    serial=[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in r.items() if k not in ['e','diagonals']} for r in refs]
    out=dict(geometry=geometry,T0=T0,J_E=.35,J_B_initial=2.,initial_entropy=s0,dt=.04,
             equilibrium=serial,runs=runs,refinement=refinement,
             entropy_conservation_error=float(abs(entropy_final-s0)),
             warning='Temperatures in these plots are energy-matched Gibbs diagnostics, NOT ancilla thermometer estimates. Heat-capacity peaks are finite-size crossovers.')
    (ROOT/'cosmology_results.json').write_text(json.dumps(out,indent=2)+'\n')
    plot(out)

def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'radiation':'#168a8a','matter':'#cb7a20','dark_energy':'#824aaf'}
    labels={'radiation':'Radiation (w=1/3)','matter':'Matter (w=0)','dark_energy':'Dark energy (w=-1)'}
    # Same redshift interval at matched initial Hubble rate; separate rate panels.
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for j,h0 in enumerate(RATES):
        for hist in HISTORIES:
            r=next(x for x in data['runs'] if x['history']==hist and x['H0']==h0)
            a=np.array([x['a'] for x in r['rows']]);temp=np.array([x['temperature_energy_matched'] for x in r['rows']])
            axs[0,j].plot(a,temp,label=labels[hist],color=colors[hist],lw=2)
            axs[1,j].plot(a,[x['observable_residual'][2] for x in r['rows']],color=colors[hist],lw=2)
        refs=data['equilibrium'];a=np.array([r['a'] for r in refs])
        axs[0,j].plot(a,[r['peak_temperature'] for r in refs],'k:',label='Heat-capacity crossover')
        axs[0,j].plot(a,[r['iso_temperature'] for r in refs],'k--',label='Isentropic Gibbs reference')
        axs[0,j].plot(a,T0/a,color='gray',ls='-.',label='T₀/a (radiation-like rule)')
        axs[0,j].set_title(f'Initial expansion rate H₀={h0}')
        axs[1,j].axhline(0,color='black',lw=.7)
        for ax in axs[:,j]:ax.set_xlabel('a/aᵢ = (1+zᵢ)/(1+z)');ax.grid(alpha=.2)
    axs[0,0].set_ylabel('Energy-matched Gibbs T (model units)')
    axs[1,0].set_ylabel('Wilson loop: actual − Gibbs at matched energy')
    axs[0,0].legend(fontsize=7)
    fig.suptitle('3×3 Z₂ gauge patch: expansion history, crossover and failure of Gibbs predictions')
    fig.savefig(ROOT/'cosmology_overview.png',dpi=190);fig.savefig(ROOT/'cosmology_overview.pdf')
    fig,axs=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
    for hist in HISTORIES:
        for h0,ls in zip(RATES,[':', '--','-']):
            r=next(x for x in data['runs'] if x['history']==hist and x['H0']==h0)
            a=[x['a'] for x in r['rows']]
            axs[0].plot(a,[x['normalized_cooling'] for x in r['rows']],color=colors[hist],ls=ls,label=f'{hist}, H₀={h0}')
            axs[1].plot(a,[x['excess_over_isentrope'] for x in r['rows']],color=colors[hist],ls=ls)
            axs[2].plot(a,[x['relative_entropy_to_gibbs'] for x in r['rows']],color=colors[hist],ls=ls)
    axs[0].plot(GRID,[r['a']*r['iso_temperature']/T0 for r in data['equilibrium']],'k-',lw=2,label='Equilibrium isentrope')
    axs[0].axhline(1,color='gray');axs[1].axhline(0,color='gray');axs[2].axhline(0,color='gray')
    axs[0].set_ylabel('a T_energy / T₀');axs[1].set_ylabel('T_energy / T_isentropic − 1');axs[2].set_ylabel('D(ρ || Gibbs_energy), nats')
    axs[0].legend(fontsize=6)
    for ax in axs:ax.set_xlabel('Relative scale factor a/aᵢ');ax.grid(alpha=.2)
    fig.suptitle('Separate non-radiation cooling from actual departure from equilibrium')
    fig.savefig(ROOT/'cosmology_nonequilibrium.png',dpi=190);fig.savefig(ROOT/'cosmology_nonequilibrium.pdf')
    fig,axs=plt.subplots(1,3,figsize=(14,4.4),layout='constrained')
    for j,(idx,title) in enumerate([(0,'Central plaquette'),(1,'Internal electric field'),(2,'2×2-area Wilson loop')]):
        for hist in HISTORIES:
            r=next(x for x in data['runs'] if x['history']==hist and x['H0']==.8)
            a=[x['a'] for x in r['rows']]
            axs[j].plot(a,[x['observables'][idx] for x in r['rows']],color=colors[hist],label=labels[hist])
            axs[j].plot(a,[x['equilibrium_observables'][idx] for x in r['rows']],color=colors[hist],ls='--')
        axs[j].set_title(title);axs[j].set_xlabel('Relative scale factor a/aᵢ');axs[j].grid(alpha=.2)
    axs[0].set_ylabel('Expectation value');axs[0].legend(fontsize=7)
    fig.suptitle('Fast expansion H₀=0.8: actual dynamics (solid) vs energy-matched Gibbs (dashed)')
    fig.savefig(ROOT/'cosmology_observables.png',dpi=190);fig.savefig(ROOT/'cosmology_observables.pdf')

if __name__=='__main__':run()
