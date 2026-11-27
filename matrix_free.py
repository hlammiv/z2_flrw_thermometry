"""Matrix-free drop-in for square_probe.Patch (TPQ, history and detector paths).

Patch stores index tables (perms, z, link_values, index) that grow as
n_plaquettes x 2^n int64: about 30 GB at 5x5. FreePatch keeps only the electric
diagonal (2^n floats) and implements pauli, magnetic and h_action with reshape
views (bit q of the index is one axis). The arithmetic is done in the same order
as Patch. With low_bits=0 results are bitwise identical to Patch; the default
low_bits=5 applies the 5 lowest bits as one small dense matrix product (BLAS),
which is ~1.5-2x faster and agrees to ~1e-15 (tested in test_matrix_free.py).
backend='numba' (the default when numba is installed) replaces these by the
single-pass kernels in fast_kernels.py, which are bitwise identical to Patch and
~5-9x faster than the numpy path; low_bits is then unused.

Not supported: perms, z, index, link_values, dense_h, initial, field, joint, i.e.
the EPoQ samplers and the exact dense scripts. Use make_patch() to pick a class.
"""
import numpy as np
try:
    import fast_kernels as fk
except ImportError:          # numba not installed: numpy path only
    fk=None

AUTO_FREE=20      # make_patch uses FreePatch from this many plaquettes up


def adjacency(nx,ny):
    """Plaquettes bounding each link, same order as Patch.adj."""
    adj=[]
    for y in range(ny+1):
        for x in range(nx):adj.append([x+nx*q for q in [y-1,y] if 0<=q<ny])
    for y in range(ny):
        for x in range(nx+1):adj.append([q+nx*y for q in [x-1,x] if 0<=q<nx])
    return adj


class FreePatch:
    def __init__(self,nx,ny,je=.35,jb=.7,chunk=2**20,low_bits=5,backend='auto'):
        if backend=='auto':backend='numba' if fk is not None else 'numpy'
        if backend=='numba' and fk is None:raise ImportError('backend numba requested but numba is not installed')
        self.backend=backend
        self.nx,self.ny,self.je,self.jb=nx,ny,je,jb
        self.n=nx*ny;self.d=2**self.n;self.adj=adjacency(nx,ny);self.k=min(low_bits,self.n)
        self.electric=np.empty(self.d)
        for s in range(0,self.d,chunk):   # integer link sum per chunk: exact, as Patch
            idx=np.arange(s,min(s+chunk,self.d),dtype=np.int64);links=np.zeros(len(idx),dtype=np.int64)
            for a in self.adj:
                par=np.zeros(len(idx),dtype=np.int64)
                for q in a:par^=(idx>>q)&1
                links+=1-2*par
            self.electric[s:s+len(idx)]=-je*links
        self.center=(nx//2)+nx*(ny//2)
        self.probes=[('plaquette',1<<self.center,0),('electric',0,(1<<0)|(1<<1))]
        area=sum(1<<(x+nx*y) for y in range(2) for x in range(2))
        self.observables=[('plaquette',1<<self.center,0),('electric',0,3),
                          ('Wilson_2x2',area,0),('Y_center',1<<self.center,1<<self.center)]

    def bit_view(self,psi,q):
        """View of a C-contiguous psi with bit q of the first index as axis 1."""
        return psi.reshape((2**(self.n-q-1),2,2**q)+psi.shape[1:])

    def flip(self,psi,q):
        """psi[index ^ (1<<q)] (a copy)."""
        return self.bit_view(np.ascontiguousarray(psi),q)[:,::-1].reshape(psi.shape)

    @staticmethod
    def as2d(psi,dtype=None):
        """C-contiguous (d, m) view or copy of psi."""
        x=np.ascontiguousarray(psi,dtype=dtype)
        return x.reshape(x.shape[0],-1)

    def field_sum(self,psi):
        """sum_q psi[index ^ (1<<q)], summed in the same order as Patch.h_action."""
        if self.backend=='numba':
            x=self.as2d(psi);return fk.field_sum_blocked(x,self.n,fk.block_bits(x.shape[1],x.itemsize,self.n)).reshape(psi.shape)
        psi=np.ascontiguousarray(psi);out=self.low_block(psi,self.flip_matrix())
        for q in range(self.k,self.n):   # pairwise in place: out[i] += psi[i ^ bit], no full copies
            vo,vp=self.bit_view(out,q),self.bit_view(psi,q)
            vo[:,0]+=vp[:,1];vo[:,1]+=vp[:,0]
        return out

    def flip_matrix(self):
        m=np.zeros((2**self.k,2**self.k));i=np.arange(2**self.k)
        for q in range(self.k):m[i,i^(1<<q)]+=1
        return m

    def low_block(self,psi,m):
        """Apply a 2^k x 2^k matrix m to the lowest k bits of the index (k = 0: zeros)."""
        if not self.k:return np.zeros(psi.shape,dtype=np.result_type(psi,m))
        cols=int(np.prod(psi.shape[1:]))
        if cols<=4:   # one wide GEMM with m kron I_cols (fast for few columns)
            return (psi.reshape(-1,2**self.k*cols)@np.kron(m,np.eye(cols)).T).reshape(psi.shape)
        return np.matmul(m,psi.reshape(-1,2**self.k,cols)).reshape(psi.shape)   # many columns: batched

    def pauli(self,psi,xmask,zmask):
        # P=i^(number Y) X^x Z^z. Phase is evaluated on the input index (as Patch).
        if self.backend=='numba':
            phase=complex((1j)**((xmask&zmask).bit_count()))
            return fk.pauli(self.as2d(psi),xmask,zmask,phase,self.n).reshape(psi.shape)
        y=np.array(psi,dtype=np.result_type(psi,np.complex128) if (xmask&zmask) else psi.dtype,order='C',copy=True)
        for q in range(self.n):
            if zmask&(1<<q):self.bit_view(y,q)[:,1]*=-1
        phase=(1j)**((xmask&zmask).bit_count())
        if xmask:
            axes=tuple(self.n-1-q for q in range(self.n) if xmask&(1<<q))
            y=np.flip(y.reshape((2,)*self.n+psi.shape[1:]),axis=axes).reshape(psi.shape)
        return phase*y

    def h_action(self,t,psi,rate):
        if self.backend=='numba':
            return fk.h_apply_contig(self.as2d(psi),self.electric,self.jb*np.exp(-2*rate*t),self.n).reshape(psi.shape)
        out=self.electric.reshape((-1,)+(1,)*(psi.ndim-1))*psi
        return out-self.jb*np.exp(-2*rate*t)*self.field_sum(psi)

    def magnetic(self,psi,angle):
        """prod_q exp(i angle X_q) psi, updated pairwise in place on one copy."""
        c,s=np.cos(angle),1j*np.sin(angle)
        if self.backend=='numba':
            x=np.array(psi,dtype=np.result_type(psi,np.complex128),order='C',copy=True)
            y=x.reshape(x.shape[0],-1);B=min(self.n,10 if y.shape[1]<=2 else 12)
            fk.magnetic_real_blocked(y.view(np.float64),float(np.cos(angle)),float(np.sin(angle)),self.n,B);return x
        if self.k:
            u=np.array([[c,s],[s,c]]);m=np.ones((1,1))
            for q in range(self.k):m=np.kron(u,m)    # bit q is the (q+1)-th least significant factor
            psi=self.low_block(np.ascontiguousarray(psi,dtype=np.result_type(psi,np.complex128)),m)
        else:psi=np.array(psi,dtype=np.result_type(psi,np.complex128),order='C',copy=True)
        for q in range(self.k,self.n):
            v=self.bit_view(psi,q);a=v[:,0].copy()
            v[:,0]=c*a+s*v[:,1]
            v[:,1]=c*v[:,1]+s*a
        return psi


def like(p,jb):
    """A patch of the same class and settings as p with a different jb (frozen backgrounds)."""
    if isinstance(p,FreePatch):return FreePatch(p.nx,p.ny,je=p.je,jb=jb,low_bits=p.k,backend=p.backend)
    return type(p)(p.nx,p.ny,je=p.je,jb=jb)


def make_patch(nx,ny,je=.35,jb=.7,matrix_free=None,low_bits=5):
    """FreePatch for large patches (or when asked), else square_probe.Patch."""
    if matrix_free is None:matrix_free=nx*ny>=AUTO_FREE
    if matrix_free:return FreePatch(nx,ny,je=je,jb=jb,low_bits=low_bits)
    from square_probe import Patch
    return Patch(nx,ny,je=je,jb=jb)
