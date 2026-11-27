"""Stationary finite-window thermal null, independent of EPoQ/TPQ estimators.

Known-spectrum classical reference, not a spectrum-free hardware thermometer.
Uses leading-order detector perturbation theory; compares with full joint
Trotter dynamics on 2x2 at multiple couplings and time steps.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from square_probe import Patch
from thermal_estimators import evolve

ROOT=Path(__file__).resolve().parent

def window_transform(omega,duration):
    """Integral_0^tau sin^2(pi t/tau) exp(i omega t) dt, including removable poles."""
    def integral(w):
        return duration*np.exp(.5j*w*duration)*np.sinc(w*duration/(2*np.pi))
    shift=2*np.pi/duration
    return .5*integral(omega)-.25*(integral(omega+shift)+integral(omega-shift))

def kernels(p,e,v,probe,gap,duration):
    matrix=v.conj().T@p.pauli(v,*probe[1:])
    delta=e[:,None]-e[None,:]
    # Column n labels the initial energy eigenstate. Sum final m.
    return np.array([np.sum(abs(matrix*window_transform(delta+sign*gap,duration))**2,axis=0)
                     for sign in [1,-1]])

def prediction(e,kernel,beta,lam):
    pop=np.exp(-beta*(e-e.min()));pop/=pop.sum()
    return lam**2*(kernel@pop)

def fit_beta(e,kernel,probabilities,lam):
    """Asimov Bernoulli cross-entropy fit; no statistical interval implied."""
    def loss(beta):
        pr=prediction(e,kernel,beta,lam)
        if np.any(pr<=0) or np.any(pr>=1):return np.inf
        return -np.sum(probabilities*np.log(pr)+(1-probabilities)*np.log1p(-pr))
    result=minimize_scalar(loss,bounds=(.01,3.),method='bounded',options={'xatol':1e-10})
    if not result.success:raise RuntimeError(result.message)
    return float(result.x)

def run():
    beta=1/1.8;scan=[]
    p=Patch(3,3,jb=2.);e,v=np.linalg.eigh(p.dense_h())
    for probe in p.probes:
        for gap in [1.,2.8,4.]:
            for duration in [2.,4.,8.,16.,32.]:
                k=kernels(p,e,v,probe,gap,duration);pr=prediction(e,k,beta,.005)
                scan.append(dict(probe=probe[0],gap=gap,duration=duration,
                    beta_raw=float(np.log(pr[1]/pr[0])/gap),probabilities=pr.tolist(),
                    expected_min_flips_at_million_shots=float(pr.min()*1e6)))
    p=Patch(2,2,jb=2.);e,v=np.linalg.eigh(p.dense_h())
    pop=np.exp(-beta*(e-e.min()));pop/=pop.sum();initial=v*np.sqrt(pop)
    checks=[]
    for duration in [2.,8.]:
        channels=[(probe,gap) for probe in p.probes for gap in [1.,2.8,4.]]
        k=np.array([kernels(p,e,v,probe,gap,duration) for probe,gap in channels])
        for lam in [.04,.02]:
            for dt in [.04,.02,.01]:
                actual=[]
                for probe,gap in channels:
                    values=[]
                    for s in [0,1]:
                        final=evolve(p,initial,0,duration,0.,1.5,dt,gap,lam,probe,s)
                        values.append(float(np.sum(abs(final[:,1-s,:])**2)))
                    actual.append(values)
                actual=np.array(actual);expected=prediction(e,k,beta,lam)
                fitted=fit_beta(e,k,actual,lam)
                checks.append(dict(duration=duration,coupling=lam,dt=dt,
                    calibrated_beta=fitted,calibration_error=float(fitted-beta),
                    probabilities=actual.tolist(),leading_order_prediction=expected.tolist(),
                    raw_beta=(np.log(actual[:,1]/actual[:,0])/np.array([g for _,g in channels])).tolist(),
                    max_absolute_probability_error=float(abs(actual-expected).max())))
    out=dict(beta_initial=beta,scan_coupling=.005,scan_size=3,scan=scan,
        full_dynamics_size=2,checks=checks,
        caveats=['Static known-spectrum thermal null only; not a correction for expanding-window drift.',
        'Predictions retain order lambda^2, not higher-order backaction.',
        'Deterministic calculations have no sampling error bars; refinement curves show observed systematic shifts, not bounds.',
        'Fit comparisons are Asimov values with no shot noise or coverage claim.'])
    (ROOT/'window_calibration.json').write_text(json.dumps(out,indent=2)+'\n')
    plot(out)
    print('maximum finest-step calibrated beta errors',
          [(r['duration'],r['coupling'],r['calibration_error']) for r in checks if r['dt']==.01],flush=True)

def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for probe,ls in [('plaquette','-'),('electric','--')]:
        for gap,color in zip([1.,2.8,4.],['tab:blue','tab:orange','tab:green']):
            rows=[r for r in data['scan'] if r['probe']==probe and r['gap']==gap]
            axs[0].plot([r['duration'] for r in rows],[r['beta_raw'] for r in rows],ls+'o',color=color,label=f'{probe}, Ω={gap}')
    axs[0].axhline(data['beta_initial'],color='black',label='Prepared β')
    axs[0].set_xscale('log',base=2);axs[0].set_xlabel('Detector window duration');axs[0].set_ylabel('Raw β from filtered equilibrium response')
    axs[0].legend(fontsize=7);axs[0].grid(alpha=.2)
    for duration,color in [(2.,'tab:blue'),(8.,'tab:orange')]:
        for lam,ls in [(.04,'-'),(.02,'--')]:
            rows=[r for r in data['checks'] if r['duration']==duration and r['coupling']==lam]
            axs[1].plot([r['dt']**2 for r in rows],[r['calibration_error'] for r in rows],ls+'o',color=color,label=f'τ={duration}, λ={lam}')
    axs[1].axhline(0,color='black',lw=1);axs[1].set_xlabel('Trotter step squared');axs[1].set_ylabel('Window-aware fitted β − prepared β')
    axs[1].legend(fontsize=8);axs[1].grid(alpha=.2)
    fig.suptitle('Finite-window calibration: 3×3 spectral null and independent 2×2 joint dynamics\nDeterministic references; lines show systematic variation, not statistical confidence intervals')
    fig.savefig(ROOT/'window_calibration.png',dpi=180);fig.savefig(ROOT/'window_calibration.pdf')

if __name__=='__main__':run()
