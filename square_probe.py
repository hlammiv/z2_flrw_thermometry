"""Open rectangular Z2 gauge patches, exact pure/mixed-state joint readout.

Run OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/qc-mpl python3 research/square_probe.py
Plaquette qubit p=x+nx*y is bit p (little endian). No matter fields.
"""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_ivp
from expanding_probe import fit_balance

ROOT=Path(__file__).resolve().parent

class Patch:
    def __init__(self,nx,ny,je=.35,jb=.7):
        self.nx,self.ny,self.je,self.jb=nx,ny,je,jb
        self.n=nx*ny;self.d=2**self.n;self.index=np.arange(self.d)
        self.edges=[];self.adj=[]
        # Each original link bounds one (boundary) or two plaquettes.
        for y in range(ny+1):
            for x in range(nx):
                self.edges.append(((x,y),(x+1,y)))
                self.adj.append([x+nx*q for q in [y-1,y] if 0<=q<ny])
        for y in range(ny):
            for x in range(nx+1):
                self.edges.append(((x,y),(x,y+1)))
                self.adj.append([q+nx*y for q in [x-1,x] if 0<=q<nx])
        self.z=np.array([1-2*((self.index>>p)&1) for p in range(self.n)])
        self.link_values=np.array([np.prod(self.z[a],axis=0) for a in self.adj])
        self.electric=-je*self.link_values.sum(axis=0)
        self.perms=[self.index^(1<<p) for p in range(self.n)]
        self.center=(nx//2)+nx*(ny//2)
        self.probes=[('plaquette',1<<self.center,0),('electric',0,(1<<0)|(1<<1))]
        area=sum(1<<(x+nx*y) for y in range(2) for x in range(2))
        self.observables=[('plaquette',1<<self.center,0),('electric',0,3),
                          ('Wilson_2x2',area,0),('Y_center',1<<self.center,1<<self.center)]

    def pauli(self,psi,xmask,zmask):
        # P=i^(number Y) X^x Z^z. Phase is evaluated on the input index.
        signs=np.ones(self.d)
        for p in range(self.n):
            if zmask&(1<<p):signs*=self.z[p]
        phase=(1j)**((xmask&zmask).bit_count())
        scaled=psi*signs.reshape((-1,)+(1,)*(psi.ndim-1))
        return phase*scaled[self.index^xmask]

    def h_action(self,t,psi,rate):
        out=self.electric.reshape((-1,)+(1,)*(psi.ndim-1))*psi
        return out-self.jb*np.exp(-2*rate*t)*sum(psi[p] for p in self.perms)

    def dense_h(self):return self.h_action(0,np.eye(self.d,dtype=complex),0)

    def initial(self,kind):
        if kind=='electric':
            psi=np.zeros((self.d,1),complex);psi[0]=1;return psi
        e,v=np.linalg.eigh(self.dense_h());p=np.exp(-.7*(e-e.min()));p/=p.sum()
        return v*np.sqrt(p)

    def magnetic(self,psi,angle):
        for perm in self.perms:psi=np.cos(angle)*psi+1j*np.sin(angle)*psi[perm]
        return psi

    def field(self,psi,start,end,rate,dt):
        n=int(np.ceil((end-start)/dt))
        if not n:return psi.copy()
        dt=(end-start)/n;phase=np.exp(-.5j*dt*self.electric)[:,None]
        for k in range(n):
            t=start+(k+.5)*dt
            psi=phase*self.magnetic(phase*psi,self.jb*np.exp(-2*rate*t)*dt)
        return psi

    def joint(self,field,start,duration,rate,dt,gap,lam,probe,initial):
        psi=np.zeros((self.d,2,field.shape[1]),complex);psi[:,initial,:]=field
        n=int(np.ceil(duration/dt));dt=duration/n
        phase=np.exp(-.5j*dt*(self.electric[:,None]+np.array([0.,gap])[None,:]))[:,:,None]
        _,xm,zm=probe
        for k in range(n):
            t=start+(k+.5)*dt;angle=.5*dt*self.jb*np.exp(-2*rate*t)
            psi=self.magnetic(phase*psi,angle)
            theta=lam*dt*np.sin(np.pi*(k+.5)/n)**2
            psi=np.cos(theta)*psi-1j*np.sin(theta)*self.pauli(psi[:,::-1,:],xm,zm)
            psi=phase*self.magnetic(psi,angle)
        return psi

    def expectation(self,psi,observable):
        return float(np.vdot(psi,self.pauli(psi,*observable[1:])).real)

    def readout(self,psi,observable,shots,rng):
        norm=np.sum(abs(psi)**2,axis=(0,2))
        means=np.array([self.expectation(psi[:,s,:],observable) for s in [0,1]])
        probs=np.array([(norm-means)/2,(norm+means)/2])
        assert probs.min()>-1e-10
        probs=np.maximum(probs,0);probs/=probs.sum()
        counts=rng.multinomial(shots,probs.ravel()).reshape(2,2)
        mean=float((counts[1].sum()-counts[0].sum())/shots)
        return counts,mean,float(means.sum())

    def validate_geometry(self):
        # All 2^plaquette physical basis states satisfy all original vertex constraints.
        for y in range(self.ny+1):
            for x in range(self.nx+1):
                incident=[i for i,e in enumerate(self.edges) if (x,y) in e]
                assert np.all(np.prod(self.link_values[incident],axis=0)==1)
        assert len(self.edges)-(self.nx+1)*(self.ny+1)+1==self.n
        for p in range(self.n):
            assert sum(p in a for a in self.adj)==4
        return dict(plaquettes=self.n,links=len(self.edges),vertices=(self.nx+1)*(self.ny+1),
                    physical_qubits=self.n,total_qubits_with_probe=self.n+1,
                    horizontal_adjacencies=(self.nx-1)*self.ny,
                    vertical_adjacencies=self.nx*(self.ny-1))

def run():
    rng=np.random.default_rng(20261028);dt=.04;center=16.;shots=1_000_000
    gaps=np.tile([1.,2.8,4.],2);lambdas=[.01,.005]
    data=[];geometry={};checks={}
    for size,kind,rate in [(2,'thermal',0.),(2,'electric',0.),(2,'electric',.01),
                           (3,'electric',0.),(3,'electric',.01)]:
        p=Patch(size,size);geometry[str(size)]=p.validate_geometry();init=p.initial(kind)
        for duration in [8.,24.]:
            start=center-duration/2;end=center+duration/2
            state=p.field(init,0,start,rate,dt)
            zero=p.field(state,start,end,rate,dt)
            baseline=[p.expectation(zero,o) for o in p.observables]
            results=[]
            for lam in lambdas:
                counts=[];probabilities=[];obs=[];obs_sample=[];obs_var=[];raw=[]
                for j,gap in enumerate(gaps):
                    probe=p.probes[j//3];k=[];pr=[];means=[];samples=[];variances=[];joint=[]
                    for s in [0,1]:
                        out=p.joint(state,start,duration,rate,dt,gap,lam,probe,s)
                        pr.append(float(np.sum(abs(out[:,1-s,:])**2)))
                        flips=0;exact=[];sample=[];var=[];records={}
                        for o in p.observables:
                            cc,m,me=p.readout(out,o,shots//4,rng)
                            flips+=int(cc[:,1-s].sum());exact.append(me);sample.append(m)
                            var.append((1-m*m)/(shots//4));records[o[0]]=cc.tolist()
                        k.append(flips);means.append(exact);samples.append(sample);variances.append(var);joint.append(records)
                    counts.append(k);probabilities.append(pr)
                    obs.append(np.mean(means,axis=0));obs_sample.append(np.mean(samples,axis=0))
                    obs_var.append(np.sum(variances,axis=0)/4);raw.append(joint)
                k=np.array(counts);pr=np.array(probabilities)
                b,dev,_=fit_balance(k,shots,gaps)
                be,de,_=fit_balance(pr*shots,shots,gaps)
                results.append(dict(coupling=lam,counts=counts,probabilities=probabilities,
                    beta_fit=b,binomial_deviance=dev,beta_fit_exact=be,asimov_deviance=de,
                    resolved_channels=int(np.sum(k.min(axis=1)>=20)),
                    observables_exact=np.array(obs).tolist(),observables_sample=np.array(obs_sample).tolist(),
                    observable_variances=np.array(obs_var).tolist(),joint_counts=raw))
            exact=(4*np.array(results[1]['observables_exact'])-np.array(results[0]['observables_exact']))/3
            sampled=(4*np.array(results[1]['observables_sample'])-np.array(results[0]['observables_sample']))/3
            se=np.sqrt((16*np.array(results[1]['observable_variances'])+np.array(results[0]['observable_variances']))/9)
            data.append(dict(size=size,initial=kind,rate=rate,center=center,start=start,end=end,duration=duration,
                H_times_window=rate*duration,observables=[o[0] for o in p.observables],baseline=baseline,
                extrapolated_exact=exact.tolist(),extrapolated_sample=sampled.tolist(),extrapolated_se=se.tolist(),
                max_backaction_by_observable=np.max(abs(exact-np.array(baseline)),axis=0).tolist(),fits=results))
            print(size,kind,rate,duration,'beta',results[1]['beta_fit_exact'],'resolved',results[1]['resolved_channels'],flush=True)
    # Independent continuous-time reference on the larger square, with a real probe.
    p=Patch(3,3);init=p.initial('electric');start=0.;duration=2.;rate=.01;gap=2.8;lam=.01
    initial=np.zeros((p.d,2,1),complex);initial[:,0,:]=init
    def rhs(t,y):
        a=y.reshape(p.d,2,1)
        hp=p.h_action(t,a,rate)+a*np.array([0,gap])[None,:,None]
        hp+=lam*np.sin(np.pi*t/duration)**2*p.pauli(a[:,::-1,:],*p.probes[0][1:])
        return (-1j*hp).ravel()
    sol=solve_ivp(rhs,(0,duration),initial.ravel(),method='DOP853',rtol=2e-11,atol=2e-13)
    assert sol.success
    reference=sol.y[:,-1].reshape(p.d,2,1)
    errors=[float(np.linalg.norm(p.joint(init,0,duration,rate,d,gap,lam,p.probes[0],0)-reference)) for d in [.08,.04,.02]]
    assert errors[0]>3.5*errors[1] and errors[1]>3.5*errors[2]
    checks['joint_3x3_ode_errors']=errors
    checks['reference_norm_error']=float(abs(np.sum(abs(reference)**2)-1))
    # Full long-time step refinement, reported separately from probe backaction.
    refinement=[]
    for rate in [0.,.01]:
        states=[p.field(init,0,28,rate,d) for d in [.04,.02,.01]]
        vals=np.array([[p.expectation(s,o) for o in p.observables] for s in states])
        refinement.append(dict(rate=rate,steps=[.04,.02,.01],observables=vals.tolist(),
                               differences_to_finest=abs(vals[:-1]-vals[-1]).tolist()))
    checks['field_step_refinement_3x3']=refinement
    output=dict(seed=20261028,dt=dt,shots_per_preparation_channel_coupling=shots,
                geometry=geometry,rows=data,checks=checks,
                caveats='3x3 uses a pure electric initial state, not a thermal ensemble. Effective beta is only an operational detector ratio. No continuum, thermodynamic-limit, hardware-noise or speedup claim.')
    (ROOT/'square_results.json').write_text(json.dumps(output,indent=2)+'\n')
    plot(output)
    print(json.dumps(checks,indent=2),flush=True)

def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for x in range(4):ax[0].plot([x,x],[0,3],color='black');ax[0].plot([0,3],[x,x],color='black')
    for y in range(3):
        for x in range(3):ax[0].text(x+.5,y+.5,str(x+3*y),ha='center',va='center')
    ax[0].fill([1,2,2,1],[1,1,2,2],alpha=.2);ax[0].set_aspect('equal');ax[0].set_title('3×3 plaquettes: central probe')
    ax[0].set_xticks([]);ax[0].set_yticks([])
    rs=[r for r in data['rows'] if r['size']==3]
    for rate in [0.,.01]:
        rr=[r for r in rs if r['rate']==rate]
        ax[1].plot([r['duration'] for r in rr],[r['fits'][1]['beta_fit_exact'] for r in rr],'o-',label=f'H={rate}')
        ax[2].plot([r['duration'] for r in rr],[r['baseline'][2] for r in rr],'o-',label=f'H={rate}')
    ax[1].set_ylabel('Operational beta (exact-probability fit)');ax[1].set_xlabel('Probe window duration')
    ax[2].set_ylabel('2×2-area Wilson loop');ax[2].set_xlabel('Window duration (endpoint changes)')
    for a in ax[1:]:a.legend();a.grid(alpha=.2)
    fig.savefig(ROOT/'square_diagnostics.png',dpi=180);fig.savefig(ROOT/'square_diagnostics.pdf')

if __name__=='__main__':run()
