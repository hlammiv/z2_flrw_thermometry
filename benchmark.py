"""Small Z2 gauge-sector benchmark; classical validation, not a scalable solver.

Run: MPLCONFIGDIR=/tmp/qc-mpl python3 research/benchmark.py
Three open square plaquettes have 10 links, 8 vertices, and 3 physical qubits.
Units: hbar=k_B=1. The expansion schedule is an illustrative Z2 analogue.
"""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Z = np.diag([1., -1.]).astype(complex)

def op(a, k, n=3):
    out = np.ones((1, 1), complex)
    for j in range(n):
        out = np.kron(out, a if j == k else I)
    return out

XS = [op(X, k) for k in range(3)]
ZS = [op(Z, k) for k in range(3)]
HE = -(3*ZS[0] + 2*ZS[1] + 3*ZS[2] + ZS[0]@ZS[1] + ZS[1]@ZS[2]) * .35
HB = -sum(XS) * .7

def hamiltonian(t, conformal=False):
    a = np.exp(.12*t)
    return (HE+HB)/a if conformal else HE + HB/a**2

def gibbs(h, beta):
    e, v = np.linalg.eigh(h)
    p = np.exp(-beta*e - np.max(-beta*e)); p /= p.sum()
    return (v*p)@v.conj().T

def entropy(rho):
    p = np.linalg.eigvalsh(rho)
    p = p[p > 1e-14]
    return float(-p@np.log(p))

def diagnostics(h, rho, probes=XS):
    e, v = np.linalg.eigh(h)
    r = v.conj().T@rho@v
    p = np.maximum(np.diag(r).real, 1e-15)
    records = []
    for k, a in enumerate(probes):
        b = v.conj().T@a@v
        for n in range(len(e)):
            for m in range(n+1, len(e)):
                w = e[m]-e[n]; strength = abs(b[m,n])**2
                if w < 1e-8 or strength < 1e-8:
                    continue
                plus, minus = p[n]*strength, p[m]*strength
                records.append((w, plus, minus, k))
    arr = np.array(records)
    w, sp, sm = arr[:,0], arr[:,1], arr[:,2]
    b = np.log(sp/sm)/w
    # Signal weights are diagnostic choices, not inverse variances.
    weights = (sp+sm)/(sp+sm).sum()
    beta = float(np.sum(weights*w*w*b)/np.sum(weights*w*w))
    defect = (sm-np.exp(-beta*w)*sp)/(sm+np.exp(-beta*w)*sp)
    energy = float(np.trace(rho@h).real)
    be = brentq(lambda x: np.trace(gibbs(h,x)@h).real-energy, -100, 100)
    D = max(0., entropy(gibbs(h,be))-entropy(rho))
    comm = np.linalg.norm(h@rho-rho@h, 'fro') / ((e[-1]-e[0])*np.linalg.norm(rho,'fro'))
    return dict(beta_spectral=beta, beta_energy=be,
                beta_spread=float(np.sqrt(np.sum(weights*(b-beta)**2))),
                detailed_balance_defect=float(np.sqrt(np.sum(weights*defect**2))),
                stationarity_commutator=float(comm), relative_entropy=D,
                coherence_relative_entropy=max(0., float(-p@np.log(p))-entropy(rho))), arr

def evolve(rho, tmax, dt, conformal=False):
    steps = int(round(tmax/dt)); dt=tmax/steps
    for i in range(steps):
        a = np.exp(.12*(i+.5)*dt)
        ce, cb = (1/a,1/a) if conformal else (1.,1/a**2)
        ue = expm(-1j*dt*ce*HE/2)
        u = ue@expm(-1j*dt*cb*HB)@ue
        rho = u@rho@u.conj().T
    return rho

def probe_evolution(rho, h, a, gap, coupling, duration, initial, dt=None):
    # ancilla ordering |g>,|e>; positive gap and sigma_x interaction
    hp = np.diag([0.,gap])
    free = np.kron(h,I)+np.kron(np.eye(len(h)),hp)
    interaction = coupling*np.kron(a,X)
    if dt is None:
        u = expm(-1j*duration*(free+interaction))
    else:
        steps = int(round(duration/dt)); dt=duration/steps
        uf = expm(-1j*dt*free/2)
        u = np.linalg.matrix_power(uf@expm(-1j*dt*interaction)@uf,steps)
    anc = np.diag([1.,0.]) if initial == 0 else np.diag([0.,1.])
    out = u@np.kron(rho,anc)@u.conj().T
    marginal = np.trace(out.reshape(len(h),2,len(h),2),axis1=1,axis2=3)
    return out, marginal

def joint_counts(out, observable, shots, rng):
    # Exact joint Born probabilities for commuting terminal measurements O and Z_probe.
    probs=[]
    for sign in [-1,1]:
        po=(np.eye(len(observable))+sign*observable)/2
        for s in [0,1]:
            ps=np.diag([1-s,s])
            probs.append(max(0.,float(np.trace(out@np.kron(po,ps)).real)))
    probs=np.array(probs); probs/=probs.sum()
    counts=rng.multinomial(shots,probs).reshape(2,2)
    return counts, float((counts[1].sum()-counts[0].sum())/shots)

def run():
    rng=np.random.default_rng(20261026)
    h=hamiltonian(0); rho=gibbs(h,.7)
    equilibrium, lines=diagnostics(h,rho)
    assert abs(equilibrium['beta_spectral']-.7)<1e-10
    assert equilibrium['detailed_balance_defect']<1e-10
    assert equilibrium['relative_entropy']<1e-10
    inf,_=diagnostics(h,gibbs(h,0))
    assert abs(inf['beta_spectral'])<1e-10
    e,v=np.linalg.eigh(h)
    p=np.array([.25,.06,.21,.08,.17,.04,.12,.07]); p/=p.sum()
    nonthermal,_=diagnostics(h,(v*p)@v.conj().T)
    assert nonthermal['detailed_balance_defect']>.05
    # Off-diagonal coherence can be invisible to a population-only spectral diagnostic.
    pe=np.diag(v.conj().T@rho@v).real
    rc=np.diag(pe).astype(complex)
    rc[0,1]=rc[1,0]=.3*np.sqrt(pe[0]*pe[1])
    coherent,_=diagnostics(h,v@rc@v.conj().T)
    assert coherent['detailed_balance_defect']<1e-10
    assert coherent['stationarity_commutator']>1e-4
    curves=[]
    for t in np.linspace(0,8,41):
        r=rho.copy() if t==0 else evolve(rho,t,.02)
        d,_=diagnostics(hamiltonian(t),r)
        d.update(t=float(t),a=float(np.exp(.12*t)),plaquette=float(np.trace(r@XS[0]).real))
        curves.append(d)
    conf=evolve(rho,8,.01,True)
    expected=gibbs(hamiltonian(8,True),.7*np.exp(.12*8))
    conformal_error=float(np.linalg.norm(conf-expected))
    assert conformal_error<1e-4
    rr=[evolve(rho,3,dt) for dt in [.08,.04,.02,.005]]
    errs=[float(np.linalg.norm(r-rr[-1])) for r in rr[:-1]]
    assert errs[0]>3*errs[1] and errs[1]>3*errs[2]
    # Choose a strong equilibrium transition; exact diagonalization is benchmark-only.
    line=lines[np.argmax(lines[:,1]+lines[:,2])]
    gap=float(line[0]); a=XS[int(line[3])]; duration=80.; shots=1000000
    probe=[]
    for lam in [.005,.0025]:
        row=dict(coupling=lam,gap=gap,duration=duration,shots_per_preparation=shots)
        probs=[]; sampled=[]; means=[]
        for s in [0,1]:
            out,marg=probe_evolution(rho,h,a,gap,lam,duration,s)
            counts,mean=joint_counts(out,XS[0],shots,rng)
            probability=float(np.trace(out.reshape(8,2,8,2)[:,1-s,:,1-s]).real)
            probs.append(probability); sampled.append(counts[:,1-s].sum()/shots)
            means.append(float(np.trace(marg@XS[0]).real))
            row['ground' if s==0 else 'excited']={'transition_probability':probability,
                'joint_counts_Ominus_Oplus_by_g_e':counts.tolist(),'observable_sample_mean':mean}
        row.update(beta_exact_finite_window=float(np.log(probs[1]/probs[0])/gap),
                   beta_sampled=float(np.log(sampled[1]/sampled[0])/gap),
                   beta_standard_error=float(np.sqrt(sum((1-q)/(shots*q) for q in sampled))/gap),
                   observable_exact_mean=float(np.mean(means)))
        probe.append(row)
    zero=float(np.trace(rho@XS[0]).real)
    extrap=(4*probe[1]['observable_exact_mean']-probe[0]['observable_exact_mean'])/3
    exact,_=probe_evolution(rho,h,a,gap,.005,duration,0)
    trotter_errors=[]
    for dt in [.1,.05,.025]:
        out,_=probe_evolution(rho,h,a,gap,.005,duration,0,dt)
        trotter_errors.append(float(np.linalg.norm(out-exact)))
    assert trotter_errors[0]>3*trotter_errors[1]>9*trotter_errors[2]
    results=dict(equilibrium=equilibrium,infinite_temperature=inf,nonthermal_stationary=nonthermal,
        coherent_counterexample=coherent,conformal_control_error=conformal_error,
        dynamics_trotter_errors=errs,probe_trotter_errors=trotter_errors,
        probe_experiment=probe,observable_unperturbed=zero,observable_extrapolated=extrap,
        observable_extrapolation_error=abs(extrap-zero),expansion=curves,
        limitations='Spectral curves use dephased instantaneous populations and exact resolved lines; not a measurement of the full nonstationary Wigner spectrum. Probe experiment is stationary. No hardware or expanding-window probe validation.')
    (ROOT/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ts=[r['t'] for r in curves]
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    axs[0,0].plot(ts,[r['beta_spectral'] for r in curves],label='Resolved-line fit (dephased)')
    axs[0,0].plot(ts,[r['beta_energy'] for r in curves],label='Energy-matched Gibbs')
    axs[0,0].set_ylabel('Inverse temperature');axs[0,0].legend(fontsize=8)
    axs[0,1].plot(ts,[r['detailed_balance_defect'] for r in curves],label='Detailed-balance defect')
    axs[0,1].plot(ts,[r['stationarity_commutator'] for r in curves],label='Stationarity commutator')
    axs[0,1].legend(fontsize=8)
    axs[1,0].plot(ts,[r['relative_entropy'] for r in curves],label='D(rho || Gibbs), nats')
    axs[1,0].plot(ts,[r['coherence_relative_entropy'] for r in curves],label='Coherence contribution')
    axs[1,0].legend(fontsize=8)
    axs[1,1].plot(ts,[r['plaquette'] for r in curves]);axs[1,1].set_ylabel('Plaquette expectation')
    for ax in axs.flat: ax.set_xlabel('Proper time (model units)');ax.grid(alpha=.2)
    fig.suptitle('Three-plaquette Z2 validation: illustrative expansion, not a continuum cosmology prediction')
    fig.savefig(ROOT/'diagnostics.png',dpi=180);fig.savefig(ROOT/'diagnostics.pdf')
    print(json.dumps({k:v for k,v in results.items() if k!='expansion'},indent=2))

if __name__=='__main__':
    run()
