"""Thermal null predictions for the detector while the background expands.

Exact dense ensemble on a small patch (no sampling noise). For each expansion
history, window and detector channel it compares the actual response with
three named equilibrium nulls. They are different hypotheses:

  actual           initial Gibbs state evolved unitarily from a=1, detector
                   on during the expanding window.
  drift_energy     Gibbs state of H(a) at the window START with the actual
                   energy, then the SAME expanding window. Differs from
                   `actual` only through non-Gibbs structure built up before
                   the window.
  drift_isentropic as above, at the temperature of the equilibrium isentrope
                   through the initial state (ideal adiabatic history).
  frozen           Gibbs state of H(a_c) at the window centre with the actual
                   energy there, and a STATIC background during the window.
                   Differs from drift_energy through expansion during the
                   window (and through the energy match being made at the
                   centre rather than the start).

The operational beta of every null differs from its own 1/T because of the
finite window; that offset is the filtering effect, not nonequilibrium.
Deterministic values: there are no sampling error bars.

Detector probabilities are evaluated at leading order in the coupling,
    P_up/lambda^2 = Tr(K rho K^dagger),  P_down/lambda^2 = Tr(K^dagger rho K),
    K = sum_k step f_k exp(i gap tau_k) A_H(tau_k),
with the same midpoint steps and sin^2 window as thermal_estimators.evolve.
One unprobed pass therefore gives every gap and probe. Order-lambda^4
corrections are absent; exact_readout() provides the finite-coupling check.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from square_probe import Patch
from cosmology_scan import thermodynamics
from cosmology_scan import scale
from thermal_estimators import evolve,effects,summarize

HISTORY={'dark_energy':0.,'matter':1.5,'radiation':2.}


def time_at(a,h0,q):
    return np.log(a)/h0 if q==0 else (a**q-1)/(q*h0)


def hubble(t,h0,q):
    return h0/(1+q*h0*t)


def exact_readout(p,rho,t0,t1,h0,q,dt,gap,lam,probe):
    """Finite-coupling joint evolution (slow dense oracle); validation only."""
    eye=np.eye(p.d,dtype=complex)
    bs=[effects(p,evolve(p,eye,t0,t1,h0,q,dt,gap,lam,probe,s),p.observables[2]) for s in [0,1]]
    values=np.concatenate([[1.],*[np.einsum('ij,kji->k',rho,b).real for b in bs]])
    up,down,_,beta=summarize(np.tile(values,(2,1)),gap,bootstrap=2)['estimate']
    return dict(P_up=up,P_down=down,beta_operational=beta)


def steps_for(duration,dt):
    return 2*max(1,int(np.ceil(duration/(2*dt))))  # even, so the centre is a step boundary


def response_operators(p,t0,t1,h0,q,dt,gaps,probes):
    """Leading-order detector operators K for each (probe, gap), plus the
    field evolution from t0 to the window centre and to its end."""
    n=steps_for(t1-t0,dt);step=(t1-t0)/n;phase=np.exp(-.5j*step*p.electric)[:,None]
    u=np.eye(p.d,dtype=complex);centre=None
    ops={(probe[0],gap):np.zeros((p.d,p.d),complex) for probe in probes for gap in gaps}
    for k in range(n):
        if k==n//2:centre=u
        a=scale(t0+(k+.5)*step,h0,q);half=.5*step*p.jb/a**2
        mid=p.magnetic(phase*u,half)
        weight=step*np.sin(np.pi*(k+.5)/n)**2;tau=(k+.5)*step
        for probe in probes:
            heisenberg=mid.conj().T@p.pauli(mid,*probe[1:])
            for gap in gaps:ops[(probe[0],gap)]+=weight*np.exp(1j*gap*tau)*heisenberg
        u=phase*p.magnetic(mid,half)
    return ops,centre,u


def readout(rho,k,gap):
    up=float(np.sum((k@rho)*k.conj()).real);down=float(np.sum((k.conj().T@rho)*k.T).real)
    beta=np.log(down/up)/gap if up>0 and down>0 else np.nan
    return dict(P_up_per_coupling2=up,P_down_per_coupling2=down,beta_operational=beta)


class Model:
    def __init__(self,size,je,jb):
        self.p=Patch(size,size,je=je,jb=jb);base=self.p.dense_h()
        self.he=np.diag(self.p.electric).astype(complex);self.hb=base-self.he;self.spectra={}

    def spectrum(self,a):
        if a not in self.spectra:self.spectra[a]=np.linalg.eigh(self.he+self.hb/a**2)
        return self.spectra[a]

    def gibbs(self,a,temperature):
        e,v=self.spectrum(a);return (v*thermodynamics(e,temperature)[0])@v.conj().T

    def energy_temperature(self,a,rho):
        e,_=self.spectrum(a);en=float(np.trace(rho@(self.he+self.hb/a**2)).real)
        try:return brentq(lambda t:thermodynamics(e,t)[1]-en,.03,60.)
        except ValueError:return None  # energy outside the canonical range searched

    def isentropic_temperature(self,a,entropy):
        e,_=self.spectrum(a);return brentq(lambda t:thermodynamics(e,t)[2]-entropy,.03,60.)

    def adiabatic(self,a,temperature,a_initial=1.):
        """Slow-limit state: Gibbs weights of H(a_initial) carried level by level
        (ascending order) onto the eigenvectors of H(a). Not a thermal state."""
        e0,_=self.spectrum(a_initial);_,v=self.spectrum(a)
        return (v*thermodynamics(e0,temperature)[0])@v.conj().T


def scan(args):
    started=time.perf_counter();m=Model(args.size,args.je,args.jb);p=m.p
    e0,_=m.spectrum(1.);s0=thermodynamics(e0,args.temperature)[2];rho0=m.gibbs(1.,args.temperature)
    eye=np.eye(p.d,dtype=complex);probes=[x for x in p.probes if x[0] in args.probes];frozen_cache={};cells=[]
    cases=[('static',0.,1.)]+[(h,h0,a) for h in args.histories for h0 in args.h0 for a in args.centres]
    for history,h0,a_c in cases:
        q=HISTORY.get(history,1.5);t_c=0. if h0==0 else time_at(a_c,h0,q)
        for tau in args.durations:
            # A static background has no preferred time; start its window at zero.
            t0=0. if h0==0 else t_c-tau/2
            if t0<0:continue
            t1=t0+tau;a0=1. if h0==0 else float((1+q*h0*t0)**(1/q) if q else np.exp(h0*t0))
            u0=evolve(p,eye,0,t0,h0,q,args.dt);rho_start=u0@rho0@u0.conj().T
            ops,centre,_=response_operators(p,t0,t1,h0,q,args.dt,args.gaps,probes)
            uc=centre@u0 if h0 else u0;rho_centre=uc@rho0@uc.conj().T
            temps=dict(energy_start=m.energy_temperature(a0,rho_start),energy_centre=m.energy_temperature(a_c,rho_centre),
                       isentropic_start=m.isentropic_temperature(a0,s0),isentropic_centre=m.isentropic_temperature(a_c,s0))
            if (a_c,tau) not in frozen_cache:
                pa=Patch(args.size,args.size,je=args.je,jb=args.jb/a_c**2)
                frozen_cache[(a_c,tau)]=response_operators(pa,0.,tau,0.,1.5,args.dt,args.gaps,probes)[0]
            states=dict(actual=rho_start,drift_isentropic=m.gibbs(a0,temps['isentropic_start']),
                drift_energy=None if temps['energy_start'] is None else m.gibbs(a0,temps['energy_start']),
                adiabatic=m.adiabatic(a0,args.temperature))
            frozen_state=None if temps['energy_centre'] is None else m.gibbs(a_c,temps['energy_centre'])
            for (probe,gap),k in ops.items():
                out=dict(history=history,h0=h0,a_centre=a_c,a_start=a0,t_start=t0,t_centre=t_c,duration=tau,
                    hubble_times_duration=hubble(t_c,h0,q)*tau,probe=probe,gap=gap,temperatures=temps)
                for name,rho in states.items():out[name]=None if rho is None else readout(rho,k,gap)
                out['frozen']=None if frozen_state is None else readout(frozen_state,frozen_cache[(a_c,tau)][(probe,gap)],gap)
                cells.append(out)
            print(history,h0,a_c,tau,round(time.perf_counter()-started),'s',flush=True)
    return dict(config=vars(args),initial_entropy=s0,cells=cells,wall_seconds=time.perf_counter()-started,
        caveats=['Deterministic exact-ensemble values on one small open patch; no sampling error.',
        'One real-time step; step refinement is a separate run.',
        'Nulls assume a known spectrum (dense oracle); they are validation references, not a scalable protocol.',
        'Energy-matched temperatures are diagnostics of the simulated state, not measured temperatures.',
        'Leading order in the detector coupling; order-coupling^4 corrections are not included.',
        'adiabatic is the level-by-level slow-limit state at the window start, evolved through the same window; it ignores level crossings and is not thermal.'])


def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    return x


def parser():
    ap=argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--size',type=int,default=3);ap.add_argument('--temperature',type=float,default=1.8)
    ap.add_argument('--je',type=float,default=.35);ap.add_argument('--jb',type=float,default=2.)
    ap.add_argument('--histories',nargs='+',choices=sorted(HISTORY),default=sorted(HISTORY))
    ap.add_argument('--h0',type=float,nargs='+',default=[.05,.2,.8])
    ap.add_argument('--centres',type=float,nargs='+',default=[1.5,2.,2.5],help='scale factor at window centre')
    ap.add_argument('--durations',type=float,nargs='+',default=[1.,2.,4.,8.])
    ap.add_argument('--probes',nargs='+',choices=['plaquette','electric'],default=['plaquette','electric'])
    ap.add_argument('--gaps',type=float,nargs='+',default=[1.,2.8,4.])
    ap.add_argument('--dt',type=float,default=.04);ap.add_argument('--outdir',required=True)
    return ap


if __name__=='__main__':
    args=parser().parse_args();outdir=Path(args.outdir);outdir.mkdir(parents=True,exist_ok=True)
    path=outdir/f'evolving_null_{args.size}x{args.size}.json'
    if path.exists():raise SystemExit(f'{path} exists; choose a new --outdir')
    path.write_text(json.dumps(clean(scan(args)),indent=2)+'\n');print('saved',path,flush=True)
