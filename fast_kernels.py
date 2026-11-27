"""Numba kernels for FreePatch (state vectors indexed by plaquette bits).

All kernels act on 2-D C-contiguous arrays (d, m), with m the product of the
trailing axes (TPQ columns, probe components). Each one does, per element, the
same arithmetic in the same order as square_probe.Patch, so results are bitwise
identical to Patch (tested in test_fast_kernels.py). Single-threaded on purpose:
jobs share a machine and are counted as one core each.

  magnetic(psi, c, cs)       in place: prod_q (c + cs X_q) psi, cs = 1j*sin(angle)
  field_sum(psi, n)          sum_q psi[i ^ (1<<q)] (one pass over i)
  h_apply(psi, e, coef, n)   e[i] psi[i] - coef * field_sum(psi)
  pauli(psi, x, z, phase, n) phase * (-1)^{popcount(j & z)} psi[j], j = i ^ x
  project(v, inv, chi, scale) scale * sum_g chi_g v[inv_g[i]] (D4 sector projector)

FreePatch uses the faster variants further down: magnetic_real_blocked (real arithmetic
on the float view, low bits per cache block, high bits two per pass) and h_apply_contig
(q-ascending accumulation with contiguous inner loops). The simple kernels above are
kept as references; every variant is tested for bitwise equality with Patch.
"""
import numpy as np
import numba as nb


@nb.njit(cache=True)
def magnetic(psi,c,cs,n):
    d,m=psi.shape
    for q in range(n):
        st=1<<q
        for i0 in range(0,d,2*st):
            for j in range(i0,i0+st):
                for k in range(m):
                    a=psi[j,k];b=psi[j+st,k]
                    psi[j,k]=c*a+cs*b
                    psi[j+st,k]=c*b+cs*a
    return psi


@nb.njit(cache=True)
def field_sum(psi,n):
    d,m=psi.shape;out=np.zeros_like(psi)
    for i in range(d):
        for q in range(n):
            j=i^(1<<q)
            for k in range(m):out[i,k]+=psi[j,k]
    return out


@nb.njit(cache=True)
def h_apply(psi,e,coef,n):
    d,m=psi.shape;out=np.empty_like(psi);acc=np.empty(m,dtype=psi.dtype)
    for i in range(d):
        for k in range(m):acc[k]=0
        for q in range(n):
            j=i^(1<<q)
            for k in range(m):acc[k]+=psi[j,k]
        for k in range(m):out[i,k]=e[i]*psi[i,k]-coef*acc[k]
    return out


@nb.njit(cache=True)
def _parity(x):
    p=0
    while x:
        p^=1;x&=x-1
    return p


@nb.njit(cache=True)
def pauli(psi,x,z,phase,n):
    d,m=psi.shape;out=np.empty(psi.shape,dtype=np.complex128)
    for i in range(d):
        j=i^x;sg=-1. if _parity(j&z) else 1.
        for k in range(m):out[i,k]=phase*(psi[j,k]*sg)
    return out


@nb.njit(cache=True)
def project(v,inv,chi,scale):
    d,m=v.shape;g=inv.shape[0];out=np.zeros_like(v)
    for i in range(d):
        for t in range(g):
            if chi[t]==0:continue
            j=inv[t,i]
            for k in range(m):out[i,k]+=chi[t]*v[j,k]
        for k in range(m):out[i,k]*=scale
    return out


# ---------------------------------------------------------------- cache-blocked versions
# Same per-element operation order as the kernels above (so still bitwise identical to
# Patch): low bits q < B inside blocks of 2^B rows that stay in cache, then the high bits
# in ascending order, two per pass over the state.

def block_bits(m,itemsize,n,target=1<<17):
    """Rows per block (as a power of 2) so that one block is about `target` bytes."""
    b=max(1,int(np.log2(max(1,target//(m*itemsize)))))
    return min(b,n)


@nb.njit(cache=True)
def magnetic_blocked(psi,c,cs,n,B):
    d,m=psi.shape;bs=1<<B
    for base in range(0,d,bs):
        for q in range(B):
            st=1<<q
            for i0 in range(base,base+bs,2*st):
                for j in range(i0,i0+st):
                    for k in range(m):
                        a=psi[j,k];b=psi[j+st,k]
                        psi[j,k]=c*a+cs*b;psi[j+st,k]=c*b+cs*a
    q=B
    while q<n:
        if q+1<n:
            s1=1<<q;s2=1<<(q+1)
            for i0 in range(0,d,2*s2):
                for i in range(i0,i0+s1):
                    for k in range(m):
                        a0=psi[i,k];a1=psi[i+s1,k];a2=psi[i+s2,k];a3=psi[i+s1+s2,k]
                        b0=c*a0+cs*a1;b1=c*a1+cs*a0;b2=c*a2+cs*a3;b3=c*a3+cs*a2      # bit q
                        psi[i,k]=c*b0+cs*b2;psi[i+s2,k]=c*b2+cs*b0                    # bit q+1
                        psi[i+s1,k]=c*b1+cs*b3;psi[i+s1+s2,k]=c*b3+cs*b1
            q+=2
        else:
            st=1<<q
            for i0 in range(0,d,2*st):
                for j in range(i0,i0+st):
                    for k in range(m):
                        a=psi[j,k];b=psi[j+st,k]
                        psi[j,k]=c*a+cs*b;psi[j+st,k]=c*b+cs*a
            q+=1
    return psi


@nb.njit(cache=True)
def h_apply_blocked(psi,e,coef,n,B):
    d,m=psi.shape;bs=1<<B;out=np.empty_like(psi);acc=np.empty((bs,m),dtype=psi.dtype)
    for base in range(0,d,bs):
        for ii in range(bs):
            i=base+ii
            for k in range(m):acc[ii,k]=0
            for q in range(B):
                j=i^(1<<q)
                for k in range(m):acc[ii,k]+=psi[j,k]
        for q in range(B,n):
            pb=base^(1<<q)
            for ii in range(bs):
                for k in range(m):acc[ii,k]+=psi[pb+ii,k]
        for ii in range(bs):
            i=base+ii
            for k in range(m):out[i,k]=e[i]*psi[i,k]-coef*acc[ii,k]
    return out


@nb.njit(cache=True)
def field_sum_blocked(psi,n,B):
    d,m=psi.shape;bs=1<<B;out=np.zeros_like(psi)
    for base in range(0,d,bs):
        for ii in range(bs):
            i=base+ii
            for q in range(B):
                j=i^(1<<q)
                for k in range(m):out[i,k]+=psi[j,k]
        for q in range(B,n):
            pb=base^(1<<q)
            for ii in range(bs):
                for k in range(m):out[base+ii,k]+=psi[pb+ii,k]
    return out


# ---------------------------------------------------------------- vectorizable versions
# Real arithmetic on the (d, 2m) float view of a complex array, contiguous inner loops.
# (c + i s X) on a pair (a, b): re = c*ar - s*bi, im = c*ai + s*br. This equals NumPy's
# complex product with (0 + i s) except possibly for the sign of an exact zero.

@nb.njit(cache=True)
def _rot_pair(x,j,l,w,c,s):
    for k in range(0,w,2):
        ar=x[j,k];ai=x[j,k+1];br=x[l,k];bi=x[l,k+1]
        x[j,k]=c*ar-s*bi;x[j,k+1]=c*ai+s*br
        x[l,k]=c*br-s*ai;x[l,k+1]=c*bi+s*ar


@nb.njit(cache=True)
def magnetic_real(x,c,s,n):
    """x: float64 view (d, 2m) of a complex state; prod_q (c + i s X_q) in place."""
    d,w=x.shape
    for q in range(n):
        st=1<<q
        if st>=8:
            for i0 in range(0,d,2*st):
                for j in range(i0,i0+st):
                    for k in range(0,w,2):
                        l=j+st;ar=x[j,k];ai=x[j,k+1];br=x[l,k];bi=x[l,k+1]
                        x[j,k]=c*ar-s*bi;x[j,k+1]=c*ai+s*br
                        x[l,k]=c*br-s*ai;x[l,k+1]=c*bi+s*ar
        else:
            for i0 in range(0,d,2*st):
                for j in range(i0,i0+st):_rot_pair(x,j,j+st,w,c,s)
    return x


@nb.njit(cache=True)
def h_apply_contig(psi,e,coef,n):
    """e*psi - coef*sum_q psi[i^bit], q-ascending accumulation with contiguous inner loops."""
    d,m=psi.shape;acc=np.zeros_like(psi)
    for q in range(n):
        st=1<<q
        for i0 in range(0,d,2*st):
            for j in range(st):
                for k in range(m):
                    acc[i0+j,k]+=psi[i0+st+j,k]
                    acc[i0+st+j,k]+=psi[i0+j,k]
    out=np.empty_like(psi)
    for i in range(d):
        for k in range(m):out[i,k]=e[i]*psi[i,k]-coef*acc[i,k]
    return out


@nb.njit(cache=True)
def magnetic_real_blocked(x,c,s,n,B):
    """magnetic_real with the low B bits done per cache block and high bits two per pass."""
    d,w=x.shape;bs=1<<B
    for base in range(0,d,bs):
        for q in range(B):
            st=1<<q
            for i0 in range(base,base+bs,2*st):
                for j in range(i0,i0+st):
                    for k in range(0,w,2):
                        l=j+st;ar=x[j,k];ai=x[j,k+1];br=x[l,k];bi=x[l,k+1]
                        x[j,k]=c*ar-s*bi;x[j,k+1]=c*ai+s*br
                        x[l,k]=c*br-s*ai;x[l,k+1]=c*bi+s*ar
    q=B
    while q<n:
        if q+1<n:
            s1=1<<q;s2=1<<(q+1)
            for i0 in range(0,d,2*s2):
                for i in range(i0,i0+s1):
                    for k in range(0,w,2):
                        i1=i+s1;i2=i+s2;i3=i+s1+s2
                        a0r=x[i,k];a0i=x[i,k+1];a1r=x[i1,k];a1i=x[i1,k+1]
                        a2r=x[i2,k];a2i=x[i2,k+1];a3r=x[i3,k];a3i=x[i3,k+1]
                        b0r=c*a0r-s*a1i;b0i=c*a0i+s*a1r;b1r=c*a1r-s*a0i;b1i=c*a1i+s*a0r   # bit q
                        b2r=c*a2r-s*a3i;b2i=c*a2i+s*a3r;b3r=c*a3r-s*a2i;b3i=c*a3i+s*a2r
                        x[i,k]=c*b0r-s*b2i;x[i,k+1]=c*b0i+s*b2r;x[i2,k]=c*b2r-s*b0i;x[i2,k+1]=c*b2i+s*b0r   # bit q+1
                        x[i1,k]=c*b1r-s*b3i;x[i1,k+1]=c*b1i+s*b3r;x[i3,k]=c*b3r-s*b1i;x[i3,k+1]=c*b3i+s*b1r
            q+=2
        else:
            st=1<<q
            for i0 in range(0,d,2*st):
                for j in range(i0,i0+st):
                    for k in range(0,w,2):
                        l=j+st;ar=x[j,k];ai=x[j,k+1];br=x[l,k];bi=x[l,k+1]
                        x[j,k]=c*ar-s*bi;x[j,k+1]=c*ai+s*br
                        x[l,k]=c*br-s*ai;x[l,k+1]=c*bi+s*ar
            q+=1
    return x


# ---------------------------------------------------------------- detector coupling
@nb.njit(cache=True)
def probe_couple(psi,x,c,s):
    """In place on psi (d, 2, cols): psi <- c psi - i s (X^x (x) sigma^x) psi (one pass)."""
    d,two,m=psi.shape;ms=-1j*s
    for i in range(d):
        j=i^x
        if j<i:continue
        for k in range(m):
            A=psi[i,0,k];Bv=psi[i,1,k];C=psi[j,0,k];D=psi[j,1,k]
            if j==i:
                psi[i,0,k]=c*A+ms*Bv;psi[i,1,k]=c*Bv+ms*A
            else:
                psi[i,0,k]=c*A+ms*D;psi[i,1,k]=c*Bv+ms*C
                psi[j,0,k]=c*C+ms*Bv;psi[j,1,k]=c*D+ms*A
    return psi
