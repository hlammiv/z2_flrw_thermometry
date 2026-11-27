"""CuPy (CUDA) backend for the TPQ history runs and the function-based null.

Same physics and arithmetic as FreePatch + thermal_estimators._evolve_fused, on the
GPU in double precision (memory-bound kernels; the GTX 970 is ~50-100x faster than
one loaded CPU core at 5x5). Results agree with the CPU path to ~1e-12, not bitwise.
Memory at 5x5: one (d, 2) detector state is 1.07 GB; diagonal phases are applied on
the fly, so a history vector needs about 2-2.5 GB of device memory.

  GpuPatch(nx, ny, je, jb)          electric diagonal on the device; magnetic, h_apply,
                                    pauli, phase, probe_couple, expect
  evolve(p, field, ...)             fused midpoint Strang evolution (as the CPU fused path)
  detector(p, psi, ...)             exact detector numerators (as history_tpq.detector)
  tpq(p, beta, count, rng, bounds)  Chebyshev exp(-beta H/2) r with the same Gaussian
                                    draw as thermal_estimators.tpq

Arrays passed in may be NumPy (copied to the device); results that leave this module
are NumPy unless stated.
"""
import numpy as np
import cupy as cp
from scipy.special import ive
from matrix_free import adjacency
from cosmology_scan import scale

_SRC=r'''
#include <cupy/complex.cuh>
typedef complex<double> C;
extern "C" __global__ void mag_bit(C* psi,long long half,int q,int m,double c,double s){
  long long t=blockDim.x*(long long)blockIdx.x+threadIdx.x; if(t>=half)return;
  long long st=1LL<<q; long long j=((t>>q)<<(q+1))|(t&(st-1)); long long l=j|st;
  for(int k=0;k<m;k++){ C a=psi[j*m+k],b=psi[l*m+k];
    psi[j*m+k]=C(c*a.real()-s*b.imag(),c*a.imag()+s*b.real());
    psi[l*m+k]=C(c*b.real()-s*a.imag(),c*b.imag()+s*a.real()); }
}
extern "C" __global__ void h_apply_c(const C* psi,const double* e,C* out,long long d,int n,int m,double coef){
  long long i=blockDim.x*(long long)blockIdx.x+threadIdx.x; if(i>=d)return;
  for(int k=0;k<m;k++){ C acc=0; for(int q=0;q<n;q++) acc+=psi[(i^(1LL<<q))*m+k]; out[i*m+k]=e[i]*psi[i*m+k]-coef*acc; }
}
extern "C" __global__ void h_apply_r(const double* psi,const double* e,double* out,long long d,int n,int m,double coef){
  long long i=blockDim.x*(long long)blockIdx.x+threadIdx.x; if(i>=d)return;
  for(int k=0;k<m;k++){ double acc=0; for(int q=0;q<n;q++) acc+=psi[(i^(1LL<<q))*m+k]; out[i*m+k]=e[i]*psi[i*m+k]-coef*acc; }
}
// out = a*(H psi - c psi)/w*... : Chebyshev step t2 = 2 (H t1 - c t1)/w - t0, written into t0
extern "C" __global__ void cheb_c(const C* t1,C* t0,const double* e,long long d,int n,int m,double coef,double c,double w){
  long long i=blockDim.x*(long long)blockIdx.x+threadIdx.x; if(i>=d)return;
  for(int k=0;k<m;k++){ C acc=0; for(int q=0;q<n;q++) acc+=t1[(i^(1LL<<q))*m+k];
    C h=e[i]*t1[i*m+k]-coef*acc; t0[i*m+k]=2.0*(h-c*t1[i*m+k])/w-t0[i*m+k]; }
}
extern "C" __global__ void cheb_r(const double* t1,double* t0,const double* e,long long d,int n,int m,double coef,double c,double w){
  long long i=blockDim.x*(long long)blockIdx.x+threadIdx.x; if(i>=d)return;
  for(int k=0;k<m;k++){ double acc=0; for(int q=0;q<n;q++) acc+=t1[(i^(1LL<<q))*m+k];
    double h=e[i]*t1[i*m+k]-coef*acc; t0[i*m+k]=2.0*(h-c*t1[i*m+k])/w-t0[i*m+k]; }
}
// pauli: out[i] = phase * (-1)^{popc(j&z)} psi[j], j = i^x ; m columns
extern "C" __global__ void pauli_c(const C* psi,C* out,long long d,int m,long long x,long long z,C phase){
  long long i=blockDim.x*(long long)blockIdx.x+threadIdx.x; if(i>=d)return;
  long long j=i^x; double sg=(__popcll(j&z)&1)?-1.0:1.0;
  for(int k=0;k<m;k++) out[i*m+k]=phase*(psi[j*m+k]*sg);
}
// diagonal phase exp(-i f (e_i + gap*s)) on a (d, S, cols) state, S = 1 or 2
extern "C" __global__ void phase_c(C* psi,const double* e,long long d,int S,int cols,double f,double gap){
  long long i=blockDim.x*(long long)blockIdx.x+threadIdx.x; if(i>=d)return;
  for(int s=0;s<S;s++){ double th=-f*(e[i]+gap*s); C ph(cos(th),sin(th));
    for(int k=0;k<cols;k++){ long long idx=(i*S+s)*cols+k; psi[idx]=ph*psi[idx]; } }
}
// probe coupling, plaquette-type probe (z = 0): psi <- c psi - i s (X^x (x) sigma^x) psi, in place
extern "C" __global__ void couple_c(C* psi,long long d,int cols,long long x,double c,double s){
  long long i=blockDim.x*(long long)blockIdx.x+threadIdx.x; if(i>=d)return; long long j=i^x; if(j<i)return;
  C ms(0.0,-s);
  for(int k=0;k<cols;k++){ long long i0=(i*2)*cols+k,i1=(i*2+1)*cols+k,j0=(j*2)*cols+k,j1=(j*2+1)*cols+k;
    C A=psi[i0],B=psi[i1],Cc=psi[j0],D=psi[j1];
    if(j==i){ psi[i0]=c*A+ms*B; psi[i1]=c*B+ms*A; }
    else{ psi[i0]=c*A+ms*D; psi[i1]=c*B+ms*Cc; psi[j0]=c*Cc+ms*B; psi[j1]=c*D+ms*A; } }
}
'''
_mod=None
TB=256


def _k(name):
    global _mod
    if _mod is None:_mod=cp.RawModule(code=_SRC,options=('-std=c++17',))
    return _mod.get_function(name)


def _grid(n):return (int((n+TB-1)//TB),),(TB,)


class GpuPatch:
    def __init__(self,nx,ny,je=.35,jb=.7):
        from matrix_free import FreePatch
        cpu=FreePatch(nx,ny,je=je,jb=jb,backend='numpy')     # builds the electric diagonal (exact, as Patch)
        self.nx,self.ny,self.je,self.jb,self.n,self.d=nx,ny,je,jb,cpu.n,cpu.d
        self.center,self.probes,self.observables=cpu.center,cpu.probes,cpu.observables
        self.electric_cpu=cpu.electric;self.electric=cp.asarray(cpu.electric);self.backend='gpu'

    def with_jb(self,jb):
        q=GpuPatch.__new__(GpuPatch);q.__dict__.update(self.__dict__);q.jb=jb;return q

    # all methods below take and return CuPy arrays of shape (d, m) or (d, S, cols)
    def magnetic(self,psi,angle):
        """In place: prod_q exp(i angle X_q)."""
        m=psi.size//self.d;half=self.d//2;c,s=np.cos(angle),np.sin(angle);f=_k('mag_bit')
        g=_grid(half)
        for q in range(self.n):f(*g,(psi,np.int64(half),np.int32(q),np.int32(m),np.float64(c),np.float64(s)))
        return psi

    def h_apply(self,psi,coef,out=None):
        """e*psi - coef*sum_q psi[i^bit] (complex or real)."""
        m=psi.size//self.d;out=cp.empty_like(psi) if out is None else out
        f=_k('h_apply_c' if psi.dtype==cp.complex128 else 'h_apply_r')
        f(*_grid(self.d),(psi,self.electric,out,np.int64(self.d),np.int32(self.n),np.int32(m),np.float64(coef)));return out

    def cheb_step(self,t1,t0,coef,c,w):
        """In place t0 <- 2 (H t1 - c t1)/w - t0."""
        m=t1.size//self.d;f=_k('cheb_c' if t1.dtype==cp.complex128 else 'cheb_r')
        f(*_grid(self.d),(t1,t0,self.electric,np.int64(self.d),np.int32(self.n),np.int32(m),np.float64(coef),np.float64(c),np.float64(w)))
        return t0

    def pauli(self,psi,xmask,zmask):
        m=psi.size//self.d;out=cp.empty(psi.shape,dtype=cp.complex128)
        phase=complex((1j)**((xmask&zmask).bit_count()))
        _k('pauli_c')(*_grid(self.d),(cp.ascontiguousarray(psi,dtype=cp.complex128),out,np.int64(self.d),np.int32(m),np.int64(xmask),np.int64(zmask),np.complex128(phase)))
        return out

    def phase(self,psi,f,gap=0.,S=1):
        cols=psi.size//(self.d*S)
        _k('phase_c')(*_grid(self.d),(psi,self.electric,np.int64(self.d),np.int32(S),np.int32(cols),np.float64(f),np.float64(gap)));return psi

    def couple(self,psi,xmask,c,s):
        cols=psi.size//(self.d*2)
        _k('couple_c')(*_grid(self.d),(psi,np.int64(self.d),np.int32(cols),np.int64(xmask),np.float64(c),np.float64(s)));return psi

    def expect(self,psi,obs):
        """Unnormalised <psi|O|psi> per column, (columns, observables) NumPy."""
        return np.array([cp.sum(psi.conj()*self.pauli(psi,*o[1:]),axis=0).real.get() for o in obs]).T

    def energy(self,psi,coef):
        return cp.sum(psi.conj()*self.h_apply(psi,coef),axis=0).real.get()


def evolve(p,field,t0,t1,h0,q,dt,gap=None,lam=0.,probe=None,initial=0):
    """Fused midpoint Strang evolution on the device (same rearrangements as the CPU fused path)."""
    f=cp.asarray(field,dtype=cp.complex128)
    if f.ndim==1:f=f[:,None]
    if gap is None:state=f.copy();S=1;g=0.
    else:
        state=cp.zeros((p.d,2,f.shape[1]),cp.complex128);state[:,initial,:]=f;S=2;g=gap
    n=max(1,int(np.ceil((t1-t0)/dt)));step=(t1-t0)/n
    commute=gap is not None and probe[2]==0
    if gap is not None and not commute:raise NotImplementedError('GPU path supports probes without a Z part (plaquette probe)')
    p.phase(state,.5*step,g,S)
    for k in range(n):
        a=scale(t0+(k+.5)*step,h0,q)
        p.magnetic(state,step*p.jb/a**2)
        if gap is not None:
            theta=lam*step*np.sin(np.pi*(k+.5)/n)**2;p.couple(state,probe[1],np.cos(theta),np.sin(theta))
        p.phase(state,step if k<n-1 else .5*step,g,S)
    return state


def detector(p,psi,t0,t1,h0,q,dt,gap,lam,probe):
    """Exact numerators (NumPy): excited weight from ground prep, ground weight from excited prep."""
    up=evolve(p,psi,t0,t1,h0,q,dt,gap,lam,probe,0);u=cp.sum(abs(up[:,1,:])**2,axis=0).get();del up
    down=evolve(p,psi,t0,t1,h0,q,dt,gap,lam,probe,1);dn=cp.sum(abs(down[:,0,:])**2,axis=0).get();del down
    return u,dn


def tpq(p,beta,count,rng,tol=1e-15):
    """exp(-beta H/2) r for the same complex Gaussian draw as thermal_estimators.tpq.

    Chebyshev series on Gershgorin bounds: exp(-b x) = sum_k (2-delta_k0) I_k(b)(-1)^k T_k(x),
    b = beta w/2, stopped when the scaled coefficients fall below tol."""
    r=(rng.normal(size=(p.d,count))+1j*rng.normal(size=(p.d,count)))/np.sqrt(2*p.d)
    e=p.electric_cpu;lo,hi=e.min()-p.n*p.jb,e.max()+p.n*p.jb;c,w=(lo+hi)/2,(hi-lo)/2;b=beta*w/2
    K=int(b+60)
    while ive(K,b)>tol:K+=20
    coef=np.array([(1. if k==0 else 2.)*ive(k,b)*(-1)**k for k in range(K)])   # ive = I_k(b) e^{-b}
    pref=np.exp(-beta*c/2+b)                                                    # undo the e^{-b} scaling
    t0=cp.asarray(r);t1=(p.h_apply(t0,p.jb)-c*t0)/w;acc=coef[0]*t0+coef[1]*t1
    for k in range(2,K):
        p.cheb_step(t1,t0,p.jb,c,w);t0,t1=t1,t0;acc+=coef[k]*t1
    return (pref*acc).get()
