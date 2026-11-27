"""Exact gate counts of the evolution and detector circuits used in this project (counting only, no simulation).

Dual encoding of the L x L patch: one qubit per plaquette (N = L^2) plus one detector ancilla.
  H(a) = -J_E [sum_boundary Z_p + sum_internal Z_p Z_q] - (J_B/a^2) sum_p X_p
  (4L boundary links give single Z terms, 2L(L-1) internal links give ZZ terms; this matches FreePatch.adj.)
Product formula: the second-order midpoint formula of thermal_estimators.evolve with the fused rearrangement
(the diagonal half steps of consecutive steps merged), so n steps cost n + 1 diagonal layers and n X layers.
Detector (plaquette probe, gap Delta, sin^2 window of length tau): the gap term is one ancilla RZ per diagonal
layer, and the coupling exp(-i theta X_anc X_centre) is one RXX per step inside the window.

Protocols: `stopped` evolves to t_c (where a = a_end) and then runs the window on the frozen H(a_end);
`during` evolves to t_c - tau/2 and runs the window across t_c. Times follow history_tpq.schedule:
a(t) = (1 + q h0 t)^(1/q) (q = 0: exp(h0 t)), h0 = H(a_end) a_end^q.

Counted: arbitrary-angle single-qubit rotations (RZ, RX), two-qubit rotations (RZZ, RXX), CNOTs if each
two-qubit rotation is compiled as 2 CNOT + 1 RZ, and two-qubit depth per step assuming nearest-neighbour grid
connectivity with the ancilla adjacent to the centre plaquette (the grid's ZZ bonds are 4-edge-colourable).
Not counted: initial-state preparation, measurement-basis changes, routing on real hardware, and any
fault-tolerant compilation (T count, synthesis error). These are gate counts, not a resource estimate.

  python3 gate_count.py --out gate_count.json
"""
import argparse,json
import numpy as np

HIST={'dark_energy':0.,'matter':1.5,'radiation':2.}


def time_at(a,h0,q):return np.log(a)/h0 if q==0 else (a**q-1)/(q*h0)


def layer_counts(L):
    return dict(z=4*L,zz=2*L*(L-1),x=L*L)


def circuit(L,steps,window_steps):
    """steps total product-formula steps, the last window_steps of them inside the detector window."""
    c=layer_counts(L);diag=steps+1
    rz=diag*c['z']+(window_steps+1)*(1 if window_steps else 0);rzz=diag*c['zz'];rx=steps*c['x'];rxx=window_steps
    depth2=diag*4+window_steps          # 4 ZZ colour layers per diagonal layer; RXX on the ancilla adds one
    return dict(qubits=L*L+(1 if window_steps else 0),steps=steps,single_qubit_rotations=rz+rx,RZ=rz,RX=rx,RZZ=rzz,RXX=rxx,
                two_qubit_rotations=rzz+rxx,CNOT_if_2_per_rotation=2*(rzz+rxx),two_qubit_depth=depth2)


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--sizes',type=int,nargs='+',default=[3,4,5]);ap.add_argument('--a-end',type=float,nargs='+',default=[2.,4.])
    ap.add_argument('--hubble',type=float,nargs='+',default=[.1,.05]);ap.add_argument('--tau',type=float,default=4.);ap.add_argument('--dt',type=float,default=.04)
    ap.add_argument('--out',default='gate_count.json');a=ap.parse_args()
    rows=[];nw=int(np.ceil(a.tau/a.dt))
    print(f'dt {a.dt}, tau {a.tau} ({nw} window steps). Per step: L^2 RX, 4L RZ, 2L(L-1) RZZ (+1 RXX, +1 ancilla RZ in the window)')
    print(' L  a_end  H     history       t_c    stopped: steps  2q rot   CNOT    2q depth | during: steps  2q rot   CNOT')
    for L in a.sizes:
        for ae in a.a_end:
            for H in a.hubble:
                for h,q in HIST.items():
                    tc=time_at(ae,H*ae**q,q);n_pre=int(np.ceil(tc/a.dt))
                    s=circuit(L,n_pre+nw,nw)
                    pre_d=tc-a.tau/2
                    d=circuit(L,int(np.ceil(pre_d/a.dt))+nw,nw) if pre_d>0 else None
                    rows.append(dict(L=L,a_end=ae,hubble=H,history=h,t_c=tc,stopped=s,during=d))
                    print(f' {L}  {ae:4g}  {H:<5g} {h:12s} {tc:6.2f}   {s["steps"]:6d}  {s["two_qubit_rotations"]:7d} {s["CNOT_if_2_per_rotation"]:7d}  {s["two_qubit_depth"]:6d}'
                          +(f'  | {d["steps"]:6d}  {d["two_qubit_rotations"]:7d} {d["CNOT_if_2_per_rotation"]:7d}' if d else '  | window starts before t = 0'))
    json.dump(dict(config=vars(a),rows=rows,notes=__doc__),open(a.out,'w'),indent=1);print('saved',a.out)


if __name__=='__main__':
    main()
