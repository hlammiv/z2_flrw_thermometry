"""Finite-window joint readout during expanding Z2 gauge dynamics.

OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/qc-mpl python3 research/expanding_probe.py
Physical-sector exact emulation, not hardware execution or a continuum model.
"""
from pathlib import Path
import json
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.special import xlogy, xlog1py
from benchmark import HE, HB, XS, ZS, I, X, gibbs, diagnostics, joint_counts, op

ROOT=Path(__file__).resolve().parent
D=8
ID=np.eye(D,dtype=complex)
ELECTRIC=np.diag(HE).real
EB,VB=np.linalg.eigh(HB)
GAPS=np.array([1.,2.8,4.,1.,2.8,4.])
PROBES=[XS[0]]*3+[ZS[1]]*3
LAMBDAS=[.01,.005]
SHOTS=1_000_000  # per initial ancilla state per channel per coupling
CENTER=40.
DT=.02
Y0=op(np.array([[0,-1j],[1j,0]],complex),0)

def h(t,rate):
    return HE+np.exp(-2*rate*t)*HB

def prefix(t,rate):
    if t==0:return ID.copy()
    sol=solve_ivp(lambda s,y:(-1j*h(s,rate)@y.reshape(D,D)).ravel(),
                  (0,t),ID.ravel(),method='DOP853',rtol=2e-11,atol=2e-13)
    assert sol.success
    return sol.y[:,-1].reshape(D,D)

def split_prefix(t,rate,dt=DT):
    if t==0:return ID.copy()
    n=int(np.ceil(t/dt));dt=t/n
    phase=np.exp(-.5j*dt*ELECTRIC)
    u=ID.copy()
    for k in range(n):
        cb=np.exp(-2*rate*(k+.5)*dt)
        b=(VB*np.exp(-1j*dt*cb*EB))@VB.conj().T
        u=phase[:,None]*(b@(phase[:,None]*u))
    return u

def envelope(x,kind):
    return 1. if kind=='box' else np.sin(np.pi*x)**2

def circuits(start,duration,rate,dt=DT,kind='hann',frozen=None,lambdas=LAMBDAS):
    """Batch palindromic E/probe-free, B, interaction, B, E/probe-free layers.

    E contains commuting Z/ZZ terms; B contains commuting single X terms;
    every chosen interaction is a gauge-invariant physical Pauli times X_probe.
    """
    gaps=np.tile(GAPS,len(lambdas))
    lam=np.repeat(lambdas,len(GAPS))
    aa=np.array([np.kron(a,X) for a in PROBES]*len(lambdas))
    n=int(np.ceil(duration/dt));dt=duration/n
    u=np.broadcast_to(np.eye(2*D,dtype=complex),(len(gaps),2*D,2*D)).copy()
    phases=np.exp(-.5j*dt*(np.repeat(ELECTRIC,2)[None,:]+gaps[:,None]*np.tile([0,1],D)))
    for k in range(n):
        t=start+(k+.5)*dt
        cb=np.exp(-2*rate*(t if frozen is None else frozen))
        b=np.kron((VB*np.exp(-.5j*dt*cb*EB))@VB.conj().T,I)
        angle=dt*lam*envelope((k+.5)/n,kind)
        u=phases[:,:,None]*u
        u=b@u
        u=np.cos(angle)[:,None,None]*u-1j*np.sin(angle)[:,None,None]*(aa@u)
        u=b@u
        u=phases[:,:,None]*u
    return u

def effects(u):
    # Initial g -> final e, initial e -> final g; acts only on initial field.
    result=[]
    for s in [0,1]:
        k=u[:,1-s::2,s::2]
        result.append(k.conj().transpose(0,2,1)@k)
    return np.stack(result,axis=1)

def probabilities(e,rho):
    return np.clip(np.einsum('csij,ji->cs',e,rho).real,1e-15,1-1e-15)

def log_likelihood(k,n,p):
    p=np.clip(p,1e-15,1-1e-15)
    return float(np.sum(xlogy(k,p)+xlog1py(n-k,-p)))

def fit_balance(k,n,gaps=GAPS):
    """Profile binomial likelihood with independent down-amplitudes per channel."""
    def model(beta):
        r=np.exp(-beta*gaps)
        total=k.sum(axis=1)
        b=k[:,0]+r*k[:,1]+n*(1+r)
        q=2*total/(b+np.sqrt(np.maximum(b*b-8*n*r*total,0))+1e-300)
        return np.column_stack([q*r,q])
    fit=minimize_scalar(lambda b:-log_likelihood(k,n,model(b)),bounds=(-4.,4.),method='bounded')
    p=model(fit.x)
    dev=max(0.,2*(log_likelihood(k,n,k/n)-log_likelihood(k,n,p)))
    return float(fit.x),dev,p

def fit_gibbs(k,n,e,h0):
    """Finite-filter exact oracle null; not the proposed calibration-free algorithm."""
    def model(beta):return probabilities(e,gibbs(h0,beta))
    fit=minimize_scalar(lambda b:-log_likelihood(k,n,model(b)),bounds=(-4.,4.),method='bounded')
    p=model(fit.x)
    dev=max(0.,2*(log_likelihood(k,n,k/n)-log_likelihood(k,n,p)))
    return float(fit.x),dev,p

def bootstrap(k,n,fit_fn,rng,reps=99):
    beta,dev,p=fit_fn(k,n)
    devs=[];betas=[]
    for _ in range(reps):
        b,d,_=fit_fn(rng.binomial(n,p),n)
        devs.append(d);betas.append(b)
    return dict(beta=beta,deviance=dev,
                bootstrap_p=(1+sum(x>=dev for x in devs))/(reps+1),
                beta_null_bootstrap_interval=np.quantile(betas,[.025,.975]).tolist(),
                bootstrap_replicates=reps)

def direct_reference(start,duration,rate,gap,a,lam,kind):
    freep=np.kron(ID,np.diag([0.,gap])); inter=lam*np.kron(a,X)
    def rhs(t,y):
        ht=np.kron(h(t,rate),I)+freep+envelope((t-start)/duration,kind)*inter
        return (-1j*ht@y.reshape(16,16)).ravel()
    sol=solve_ivp(rhs,(start,start+duration),np.eye(16,dtype=complex).ravel(),
                  method='DOP853',rtol=2e-11,atol=2e-13)
    assert sol.success
    return sol.y[:,-1].reshape(16,16)

def initial_states():
    thermal=gibbs(h(0,0),.7)
    _,v=np.linalg.eigh(h(0,0))
    nonthermal=(v*np.array([.25,.06,.21,.08,.17,.04,.12,.07]))@v.conj().T
    pe=np.diag(v.conj().T@thermal@v).real
    rc=np.diag(pe).astype(complex);rc[0,1]=rc[1,0]=.3*np.sqrt(pe[0]*pe[1])
    coherent=v@rc@v.conj().T
    return thermal,nonthermal,coherent

def run():
    rng=np.random.default_rng(20261027)
    thermal,nonthermal,coherent=initial_states()
    scenarios=[('thermal',0.,thermal),('nonthermal',0.,nonthermal),
               ('coherent',0.,coherent),('slow_expansion',.0005,thermal),
               ('moderate_expansion',.005,thermal),('fast_expansion',.03,thermal)]
    rows=[];cache={};checks={}
    for name,rate,rho0 in scenarios:
        uc=prefix(CENTER,rate);rhoc=uc@rho0@uc.conj().T
        oracle,_=diagnostics(h(CENTER,rate),rhoc)
        for duration in [2.,8.,24.,64.]:
            start=CENTER-duration/2;end=CENTER+duration/2
            us=split_prefix(start,rate);ue=split_prefix(end,rate)
            rho=us@rho0@us.conj().T;endrho=ue@rho0@ue.conj().T
            zero=np.trace(endrho@XS[0]).real
            ue_exact=prefix(end,rate)
            zero_exact=float(np.trace(ue_exact@rho0@ue_exact.conj().T@XS[0]).real)
            key=(rate,duration)
            if key not in cache:
                u=circuits(start,duration,rate)
                uf=u if rate==0 else circuits(start,duration,rate,frozen=CENTER)
                cache[key]=(u,uf)
            u,uf=cache[key];eff=effects(u);frozen_eff=effects(uf)
            p=probabilities(eff,rho)
            counts=[];obs=[];obs_exact=[];obs_var=[];joint=[]
            ys=[];ys_exact=[];ys_var=[]
            for j in range(len(u)):
                transition=[];means=[];exactmeans=[];variances=[];js=[]
                ymeans=[];yexact=[];yvars=[]
                for s in [0,1]:
                    anc=np.diag([1-s,s]);out=u[j]@np.kron(rho,anc)@u[j].conj().T
                    cc,mean=joint_counts(out,XS[0],SHOTS//2,rng)
                    cy,ymean=joint_counts(out,Y0,SHOTS//2,rng)
                    transition.append(int(cc[:,1-s].sum()+cy[:,1-s].sum()));means.append(mean)
                    exactmeans.append(float(np.trace(out@np.kron(XS[0],I)).real))
                    variances.append((1-mean*mean)/(SHOTS//2))
                    ymeans.append(ymean);yvars.append((1-ymean*ymean)/(SHOTS//2))
                    yexact.append(float(np.trace(out@np.kron(Y0,I)).real))
                    js.append(dict(X0=cc.tolist(),Y0=cy.tolist()))
                counts.append(transition);obs.append(np.mean(means));obs_exact.append(np.mean(exactmeans))
                obs_var.append(sum(variances)/4);joint.append(js)
                ys.append(np.mean(ymeans));ys_exact.append(np.mean(yexact));ys_var.append(sum(yvars)/4)
            counts=np.array(counts);obs=np.array(obs);obs_exact=np.array(obs_exact)
            obs_var=np.array(obs_var)
            extrap=(4*obs[6:]-obs[:6])/3
            extrap_exact=(4*obs_exact[6:]-obs_exact[:6])/3
            extrap_se=np.sqrt((16*obs_var[6:]+obs_var[:6])/9)
            ys=np.array(ys);ys_exact=np.array(ys_exact);ys_var=np.array(ys_var)
            yextrap=(4*ys[6:]-ys[:6])/3
            yextrap_exact=(4*ys_exact[6:]-ys_exact[:6])/3
            yse=np.sqrt((16*ys_var[6:]+ys_var[:6])/9)
            fits=[]
            for l,lam in enumerate(LAMBDAS):
                sl=slice(6*l,6*l+6);k=counts[sl]
                raw=bootstrap(k,SHOTS,fit_balance,rng)
                finite_fn=lambda kk,nn:fit_gibbs(kk,nn,frozen_eff[sl],h(CENTER,rate))
                finite=bootstrap(k,SHOTS,finite_fn,rng)
                beta_each=np.log(p[sl,1]/p[sl,0])/GAPS
                beta,dev,_=fit_balance(SHOTS*p[sl],SHOTS)
                # This residual includes finite-filter and drift effects; not automatically physical.
                r=np.exp(-beta*GAPS)
                defect=(p[sl,0]-r*p[sl,1])/(p[sl,0]+r*p[sl,1])
                fits.append(dict(coupling=lam,probabilities=p[sl].tolist(),counts=k.tolist(),
                                 resolved_channels_at_20_flips_each=int(np.sum(np.min(k,axis=1)>=20)),
                                 beta_channels_exact=beta_each.tolist(),raw_fit=raw,
                                 beta_raw_exact=float(beta),raw_asimov_deviance=dev,
                                 raw_defect=float(np.sqrt(np.mean(defect**2))),
                                 frozen_gibbs_oracle_fit=finite,
                                 observable_max_bias=float(np.max(abs(obs_exact[sl]-zero)))))
            rows.append(dict(scenario=name,rate=rate,center=CENTER,start=start,end=end,
                duration=duration,window='hann',H_times_window=rate*duration,oracle_center=oracle,
                observable_unperturbed=float(zero),observable_extrapolated=extrap.tolist(),
                observable_unperturbed_continuous=zero_exact,
                observable_trotter_bias=float(abs(zero-zero_exact)),
                observable_extrapolated_se=extrap_se.tolist(),
                observable_extrapolated_max_exact_bias=float(np.max(abs(extrap_exact-zero))),
                observable_extrapolated_max_total_bias=float(np.max(abs(extrap_exact-zero_exact))),
                coherence_witness=dict(operator='Y0',gibbs_prediction=0.,
                    unperturbed_continuous=float(np.trace(ue_exact@rho0@ue_exact.conj().T@Y0).real),
                    extrapolated=yextrap.tolist(),extrapolated_se=yse.tolist(),
                    extrapolated_exact=yextrap_exact.tolist()),
                joint_counts=joint,fits=fits))
            print(name,duration,'raw p=',fits[1]['raw_fit']['bootstrap_p'],
                  'frozen p=',fits[1]['frozen_gibbs_oracle_fit']['bootstrap_p'],flush=True)
    # Window-shape control on a stationary thermal state (exact expectations).
    windows=[]
    for duration in [2.,8.,24.,64.]:
        for kind in ['box','hann']:
            u=circuits(0,duration,0,kind=kind,lambdas=[.005])
            p=probabilities(effects(u),thermal)
            b,d,_=fit_balance(SHOTS*p,SHOTS)
            windows.append(dict(duration=duration,window=kind,beta_fit=b,
                beta_channels=(np.log(p[:,1]/p[:,0])/GAPS).tolist(),asimov_deviance=d,
                minimum_transition_probability=float(p.min())))
    # Independent ODE validation of the fully split expanding circuit.
    start,duration,rate=10.,8.,.03
    reference=direct_reference(start,duration,rate,GAPS[1],PROBES[1],.01,'hann')
    errors=[]
    for dt in [.08,.04,.02]:
        test=circuits(start,duration,rate,dt=dt,lambdas=[.01])[1]
        errors.append(float(np.linalg.norm(test-reference)))
    assert errors[0]>3.5*errors[1] and errors[1]>3.5*errors[2],errors
    checks['combined_trotter_frobenius_errors']=errors
    checks['combined_trotter_steps']=[.08,.04,.02]
    checks['reference_unitarity_error']=float(np.linalg.norm(reference.conj().T@reference-np.eye(16)))
    # Lambda=0 must exactly factorize in the split circuit, modulo numerical roundoff.
    u=circuits(0,8,.03,lambdas=[0.])
    checks['zero_coupling_max_flip']=float(probabilities(effects(u),thermal).max())
    assert checks['zero_coupling_max_flip']<1e-12
    # Infinite temperature field has equal up/down transitions for arbitrary bipartite U.
    u=circuits(0,8,.03,lambdas=[.01])
    p=probabilities(effects(u),ID/D)
    checks['infinite_temperature_up_down_error']=float(np.max(abs(p[:,0]-p[:,1])))
    assert checks['infinite_temperature_up_down_error']<1e-12
    # Exact finite-time stationary detector compared to a time-independent exponential.
    from scipy.linalg import expm
    exact=expm(-8j*(np.kron(h(0,0),I)+np.kron(ID,np.diag([0.,GAPS[1]]))+.01*np.kron(PROBES[1],X)))
    approximate=circuits(0,8,0,kind='box',dt=.01,lambdas=[.01])[1]
    checks['static_exponential_error']=float(np.linalg.norm(exact-approximate))
    assert checks['static_exponential_error']<.001
    data=dict(seed=20261027,numpy_version=np.__version__,scipy_version=scipy.__version__,
              shots_per_setting=SHOTS,channels=[dict(operator='X0' if j<3 else 'Z1',gap=float(g)) for j,g in enumerate(GAPS)],
              dt=DT,terminal_bases=['X0','Y0'],shots_per_terminal_basis=SHOTS//2,
              rows=rows,window_controls=windows,checks=checks,
              caveat='Frozen Gibbs fits use exact response matrices and are validation oracles, not calibration-free thermality certificates during expansion.')
    (ROOT/'expanding_results.json').write_text(json.dumps(data,indent=2)+'\n')
    plot(data)
    print(json.dumps(checks,indent=2))

def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    names=['thermal','nonthermal','slow_expansion','moderate_expansion','fast_expansion']
    for name in names:
        rs=[r for r in data['rows'] if r['scenario']==name]
        ts=[r['duration'] for r in rs]
        ax[0,0].plot(ts,[r['fits'][1]['beta_raw_exact'] for r in rs],'o-',label=name)
        ax[0,1].plot(ts,[r['fits'][1]['raw_defect'] for r in rs],'o-',label=name)
        ax[1,0].plot(ts,[r['fits'][1]['frozen_gibbs_oracle_fit']['deviance'] for r in rs],'o-',label=name)
        ax[1,1].plot(ts,[r['observable_extrapolated_max_exact_bias'] for r in rs],'o-',label=name)
    ax[0,0].axhline(.7,color='gray',ls='--',label='Initial thermal beta')
    ax[0,0].set_ylabel('Raw beta fit to exact probabilities')
    ax[0,1].set_ylabel('Raw channel disagreement (includes filtering)')
    ax[1,0].set_ylabel('Frozen finite-filter Gibbs deviance (oracle)');ax[1,0].set_yscale('log')
    ax[1,1].set_ylabel('Max exact observable bias after extrapolation');ax[1,1].set_yscale('log')
    for a in ax.flat:a.set_xlabel('Window duration');a.set_xscale('log');a.grid(alpha=.2)
    ax[0,0].legend(fontsize=7)
    fig.suptitle('Joint probe during Z2 expansion: finite-window and drift effects matter')
    fig.savefig(ROOT/'expanding_diagnostics.png',dpi=180)
    fig.savefig(ROOT/'expanding_diagnostics.pdf')

if __name__=='__main__':run()
