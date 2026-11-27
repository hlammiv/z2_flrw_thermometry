"""TPQ and EPoQ primitives for the open, no-charge Z2 patch.

EPoQ uses real nonnegative boundary weights in the electric-cycle basis.
No projection onto particle excitations is made. Imaginary time belongs ONLY
to initial preparation. No dense matrices are required by either sampler.
"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply
from scipy.special import expit
from cosmology_scan import scale


def tpq(p, beta, count, rng):
    """Independent complex Gaussian trace vectors; retain their norms."""
    def action(x):
        return -.5*beta*p.h_action(0, x, 0)
    op = LinearOperator((p.d, p.d), matvec=action, matmat=action,
                        rmatvec=action, dtype=np.complex128)
    r = (rng.normal(size=(p.d,count))+1j*rng.normal(size=(p.d,count)))/np.sqrt(2*p.d)
    return expm_multiply(op, r, traceA=0.)


def evolve(p, field, t0, t1, h0, q, dt, gap=None, lam=0., probe=None, initial=0, fused=None):
    """Midpoint Strang evolution, optionally with a sin^2 detector window.

    fused (default: on for FreePatch with the numba backend) uses two exact
    rearrangements of the same product formula: the diagonal half steps of
    consecutive steps are merged into one, and, when the probe operator has no Z
    part (it then commutes with every X_q), the two magnetic half layers around the
    probe coupling are merged into one full layer, with the coupling applied by a
    single in-place kernel. Results agree with the unfused path to rounding (~1e-13).
    """
    if fused is None:fused=getattr(p,'backend',None)=='numba'
    if fused:return _evolve_fused(p,field,t0,t1,h0,q,dt,gap,lam,probe,initial)
    if gap is None:
        state=field.copy()
        energy=p.electric[:,None]
    else:
        state=np.zeros((p.d,2,field.shape[1]),complex)
        state[:,initial,:]=field
        energy=(p.electric[:,None]+np.array([0.,gap])[None,:])[:,:,None]
    n=max(1,int(np.ceil((t1-t0)/dt)));step=(t1-t0)/n
    phase=np.exp(-.5j*step*energy)
    for k in range(n):
        a=scale(t0+(k+.5)*step,h0,q)
        state=phase*state
        if gap is None:
            state=p.magnetic(state,step*p.jb/a**2)
        else:
            state=p.magnetic(state,.5*step*p.jb/a**2)
            theta=lam*step*np.sin(np.pi*(k+.5)/n)**2
            state=np.cos(theta)*state-1j*np.sin(theta)*p.pauli(state[:,::-1,:],*probe[1:])
            state=p.magnetic(state,.5*step*p.jb/a**2)
        state=phase*state
    return state


def _evolve_fused(p,field,t0,t1,h0,q,dt,gap,lam,probe,initial):
    from matrix_free import fk
    if gap is None:
        state=np.array(field,dtype=complex,order='C',copy=True);energy=p.electric[:,None]
    else:
        state=np.zeros((p.d,2,field.shape[1]),complex);state[:,initial,:]=field
        energy=(p.electric[:,None]+np.array([0.,gap])[None,:])[:,:,None]
    n=max(1,int(np.ceil((t1-t0)/dt)));step=(t1-t0)/n
    half=np.exp(-.5j*step*energy);full=half*half
    commute=gap is not None and probe[2]==0
    state*=half
    for k in range(n):
        a=scale(t0+(k+.5)*step,h0,q)
        if gap is None:
            state=p.magnetic(state,step*p.jb/a**2)
        else:
            theta=lam*step*np.sin(np.pi*(k+.5)/n)**2
            if commute:
                state=p.magnetic(state,step*p.jb/a**2)
                fk.probe_couple(state,probe[1],np.cos(theta),np.sin(theta))
            else:
                state=p.magnetic(state,.5*step*p.jb/a**2)
                state=np.cos(theta)*state-1j*np.sin(theta)*p.pauli(state[:,::-1,:],*probe[1:])
                state=p.magnetic(state,.5*step*p.jb/a**2)
        state*=full if k<n-1 else half
    return state


def joint_probabilities(p, state, observable):
    """Per-column unnormalized probabilities, order (O-,g),(O+,g),(O-,e),(O+,e)."""
    out=[]
    for s in [0,1]:
        x=state[:,s,:]
        norm=np.sum(abs(x)**2,axis=0)
        mean=np.sum(x.conj()*p.pauli(x,*observable[1:]),axis=0).real
        out.extend([(norm-mean)/2,(norm+mean)/2])
    return np.array(out).T


def effects(p, state, observable):
    """Dense oracle ONLY: joint POVM effects referred to the initial basis."""
    out=[]
    for s in [0,1]:
        x=state[:,s,:];norm=x.conj().T@x
        mean=x.conj().T@p.pauli(x,*observable[1:])
        out.extend([(norm-mean)/2,(norm+mean)/2])
    return np.array(out)


def sample_joint(probs, shots, rng):
    """Only physical circuit probabilities are rounded at machine tolerance."""
    if np.min(probs)<-1e-10:raise ValueError('Nonphysical circuit probability')
    probs=np.maximum(probs,0);probs=probs/probs.sum(axis=-1,keepdims=True)
    return np.array([rng.multinomial(shots,row)/shots for row in probs])


def epoq_records(effects_list, pairs, shots, rng):
    """Actual +/- circuit reconstruction, not binomial sampling of signed estimates.

    Returns one correlated record per boundary pair, denominator followed by
    four joint probabilities for each detector preparation. Same i,j used in
    all settings. shots=None gives exact circuit expectations.
    """
    i,j=pairs.T;diag=i==j;columns=[diag.astype(float)]
    for b in effects_list:
        center=.5*(b[:,i,i].real+b[:,j,j].real).T
        cross=b[:,i,j].real.T
        plus=center+cross;minus=center-cross
        plus[diag]=center[diag];minus[diag]=center[diag]
        if shots is not None:
            plus=sample_joint(plus,shots,rng);minus=sample_joint(minus,shots,rng)
        result=.5*(plus-minus);result[diag]=plus[diag]
        columns.extend(result.T)
    return np.array(columns).T


def tpq_records(effects_list, vectors, shots, rng):
    norms=np.sum(abs(vectors)**2,axis=0);columns=[norms]
    for b in effects_list:
        values=np.array([np.sum(vectors.conj()*(bb@vectors),axis=0).real for bb in b]).T
        if shots is not None:values=norms[:,None]*sample_joint(values/norms[:,None],shots,rng)
        columns.extend(values.T)
    return np.array(columns).T


def summarize(records, gap, bootstrap=1000, seed=0):
    """IID-unit bootstrap, with unresolved ratios reported rather than clipped.

    For MCMC callers pass independent chain means as the records. Intervals
    then resample entire independent chains, not correlated configurations.
    """
    rng=np.random.default_rng(seed)
    def transform(m):
        # Thermometry ratio does NOT require the common partition normalization.
        numerator_up=m[3:5].sum();numerator_down=m[5:7].sum()
        beta=np.log(numerator_down/numerator_up)/gap if numerator_up>0 and numerator_down>0 else np.nan
        up=down=w=np.nan
        if m[0]>0:
            probs=m[1:]/m[0]
            up=probs[2:4].sum();down=probs[4:6].sum()
            w=.5*np.sum(probs*np.tile([-1,1,-1,1],2))
        return np.array([up,down,w,beta])
    def standard_errors(sample,m):
        # Delta-method influence functions, evaluated within each bootstrap.
        cu=np.zeros(9);cu[3:5]=1;cd=np.zeros(9);cd[5:7]=1
        cw=np.r_[0.,np.tile([-.5,.5,-.5,.5],2)]
        gradients=np.full((9,4),np.nan)
        if m[0]>0:
            for j,c in enumerate([cu,cd,cw]):
                gradients[:,j]=c/m[0];gradients[0,j]-=(m@c)/m[0]**2
        if m@cu>0 and m@cd>0:gradients[:,3]=(cd/(m@cd)-cu/(m@cu))/gap
        return np.std(sample@gradients,axis=0,ddof=1)/np.sqrt(len(sample))
    mean=records.mean(axis=0);point=transform(mean);se=standard_errors(records,mean)
    draws=[];student=[]
    for _ in range(bootstrap):
        sample=records[rng.integers(len(records),size=len(records))]
        m=sample.mean(axis=0);value=transform(m);bs=standard_errors(sample,m)
        draws.append(value)
        student.append(np.divide(value-point,bs,out=np.full(4,np.nan),where=bs>1e-20))
    draws=np.array(draws);student=np.array(student)
    valid_by_metric=np.isfinite(draws)
    valid=valid_by_metric.all(axis=1)
    # Do not condition an apparently tight interval on dropping bad draws.
    ci=np.full((2,4),np.nan);percentile=ci.copy()
    for j in range(4):
        if valid_by_metric[:,j].all():
            percentile[:,j]=np.quantile(draws[:,j],[.025,.975])
            if np.isfinite(student[:,j]).all():
                ci[:,j]=point[j]-np.quantile(student[:,j],[.975,.025])*se[j]
            elif se[j]<1e-20 and np.max(abs(draws[:,j]-point[j]))<1e-12:ci[:,j]=point[j]
    return dict(names=['P_up','P_down','Wilson_2x2','beta_operational'],estimate=point.tolist(),
                ci95=ci.tolist(),percentile_ci95=percentile.tolist(),standard_error=se.tolist(),
                interval_method='studentized bootstrap with delta-method influence SE',
                invalid_bootstrap_fraction=float(1-valid.mean()),
                invalid_fraction_by_metric=(1-valid_by_metric.mean(axis=0)).tolist(),
                normalization_mean=float(mean[0]),independent_units=len(records))


def chain_diagnostics(x):
    """Mixing checks for a scalar trace x of shape (retained draws, chains).

    Split R-hat compares the two halves of every chain. tau_int sums pooled
    within-chain autocorrelations up to the first non-positive lag, a crude
    estimate that is biased low for short chains. None means not computable
    (fewer than four draws, or no variance). These use retained draws only,
    so they cannot by themselves show that burn-in was sufficient.
    """
    x=np.asarray(x,float);n,m=x.shape
    out=dict(draws=n,chains=m,chain_means=x.mean(axis=0).tolist(),
             between_chain_sd=float(x.mean(axis=0).std(ddof=1)) if m>1 else None,
             split_rhat=None,tau_int=None,effective_samples=None)
    if n<4:return out
    h=n//2;s=np.concatenate([x[:h],x[n-h:]],axis=1)
    w=s.var(axis=0,ddof=1).mean();b=h*s.mean(axis=0).var(ddof=1)
    if w>0:out['split_rhat']=float(np.sqrt(((h-1)/h*w+b/h)/w))
    c=x-x.mean(axis=0);v=(c**2).mean()
    if v>0:
        tau=1.
        for lag in range(1,n//2):
            rho=(c[:-lag]*c[lag:]).mean()/v
            if rho<=0:break
            tau+=2*rho
        out['tau_int']=float(tau);out['effective_samples']=float(n*m/tau)
    return out


class EuclideanSampler:
    """Open-time path heat bath for R_M=(exp(-eps E/2)exp(eps b sum X)
    exp(-eps E/2))^M. Independent chains vectorized; exact conditional updates.
    Temporal coupling K=log(coth(eps*b))/2. Spatial time slices have
    eps*Je couplings, with half weight at the two open endpoints.
    """
    def __init__(self,p,beta,slices,chains,rng):
        self.p=p;self.m=slices;self.rng=rng
        self.spins=rng.choice([-1,1],size=(chains,slices+1,p.n)).astype(np.int8)
        self.k=.5*np.log(1/np.tanh(beta*p.jb/slices))
        self.weights=np.full(slices+1,beta*p.je/slices);self.weights[[0,-1]]*=.5
        self.neighbors=[[] for _ in range(p.n)];self.boundary=np.zeros(p.n)
        for adj in p.adj:
            if len(adj)==1:self.boundary[adj[0]]+=1
            else:
                u,v=adj;self.neighbors[u].append(v);self.neighbors[v].append(u)

    def sweep(self):
        # Checkerboard updates of the (time,x,y) bipartite Ising graph.
        s=self.spins
        for color in [0,1]:
            for bit in range(self.p.n):
                ts=np.arange((color-bit%self.p.nx-bit//self.p.nx)%2,self.m+1,2)
                field=np.full((len(s),len(ts)),self.boundary[bit],float)
                for nb in self.neighbors[bit]:field+=s[:,ts,nb]
                field*=self.weights[ts]
                lo=ts>0;hi=ts<self.m
                field[:,lo]+=self.k*s[:,ts[lo]-1,bit]
                field[:,hi]+=self.k*s[:,ts[hi]+1,bit]
                s[:,ts,bit]=np.where(self.rng.random(field.shape)<expit(2*field),1,-1)

    def pairs(self):
        powers=1<<np.arange(self.p.n)
        return np.stack([((1-self.spins[:,t,:])//2)@powers for t in [0,-1]],axis=1)


def transfer_density(p,beta,slices):
    """Small-system oracle for the exact target of the Euclidean sampler."""
    eps=beta/slices;phase=np.exp(-eps*p.electric/2)
    step=np.diag(phase).astype(float)
    for perm in p.perms:step=np.cosh(eps*p.jb)*step+np.sinh(eps*p.jb)*step[perm]
    step=phase[:,None]*step
    return np.linalg.matrix_power(step,slices)


class MagneticEuclideanSampler:
    """Positive open paths in the Hadamard-rotated (magnetic diagonal) basis.

    Expand each exp(eps Je X_link) into a binary flip variable. X_link flips
    one boundary plaquette or two adjacent plaquettes. These terms commute.
    The symmetric diagonal factor is exp(eps Jb sum Z/2). Heat-bath moves
    toggle a flip variable and the consequent tail of the path, preserving all
    constraints exactly. Slower than the electric checkerboard sampler but
    avoids relying on a dense transformed density matrix.
    """
    def __init__(self,p,beta,slices,chains,rng):
        self.p=p;self.m=slices;self.rng=rng
        eps=beta/slices;self.log_tanh=np.log(np.tanh(eps*p.je))
        self.weights=np.full(slices+1,eps*p.jb);self.weights[[0,-1]]*=.5
        probability=np.tanh(eps*p.je)/(1+np.tanh(eps*p.je))
        self.flips=rng.random((chains,slices,len(p.adj)))<probability
        self.spins=np.empty((chains,slices+1,p.n),dtype=np.int8)
        self.spins[:,0,:]=rng.choice([-1,1],size=(chains,p.n))
        for t in range(slices):
            self.spins[:,t+1,:]=self.spins[:,t,:]
            for link,adj in enumerate(p.adj):
                for bit in adj:self.spins[:,t+1,bit]*=np.where(self.flips[:,t,link],-1,1)

    def sweep(self):
        s=self.spins
        fields=np.sum(s*self.weights[None,:,None],axis=1)
        flip=self.rng.random(fields.shape)<expit(-2*fields)
        s*=np.where(flip[:,None,:],-1,1)
        for t in range(self.m):
            for link,adj in enumerate(self.p.adj):
                field=np.zeros(len(s))
                for bit in adj:field+=s[:,t+1:,bit]@self.weights[t+1:]
                delta=(1-2*self.flips[:,t,link].astype(int))*self.log_tanh-2*field
                change=self.rng.random(len(s))<expit(delta)
                self.flips[:,t,link]^=change
                for bit in adj:s[:,t+1:,bit]*=np.where(change[:,None],-1,1)

    def pairs(self):
        powers=1<<np.arange(self.p.n)
        return np.stack([((1-self.spins[:,t,:])//2)@powers for t in [0,-1]],axis=1)


def magnetic_transfer_density(p,beta,slices):
    eps=beta/slices;phase=np.exp(eps*p.jb*p.z.sum(axis=0)/2)
    step=np.diag(phase)
    for adj in p.adj:
        mask=sum(1<<bit for bit in adj)
        step=np.cosh(eps*p.je)*step+np.sinh(eps*p.je)*step[p.index^mask]
    return np.linalg.matrix_power(phase[:,None]*step,slices)
