"""Tables for the restructured paper (paper/skeleton/tables/*.tex), generated from results on disk.

  python3 paper_tables.py
"""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent;RES=ROOT/'results';OUT=ROOT/'paper/skeleton/tables';OUT.mkdir(parents=True,exist_ok=True)
C5=RES/'lenore_20261117/campaign_5x5_overnight';FU=RES/'lenore_followups_20261130'
HIST=['dark_energy','matter','radiation'];LAB={'dark_energy':'dark energy','matter':'matter','radiation':'radiation'};T0S=[1.8,1.4,1.1]


def load(p):return json.loads(Path(p).read_text())


def pm(v,e,scale=1.,dig=3):
    """value(error) with the error in units of the last digit."""
    v,e=v*scale,e*scale;q=10**dig;return f'${v:+.{dig}f}({round(e*q):d})$'


def pfmt(p):
    if p<1e-10:return r'$<10^{-10}$'
    if p<1e-3:m,x=f'{p:.0e}'.split('e');return rf'${m}\times10^{{{int(x)}}}$'
    return f'${p:.2g}$' if p<.1 else f'${p:.2f}$'


def significance():
    """Departure from the adiabatic null at a_end = 4, H = 0.1: L=5 P_down ratio, centred 3x3 loop, Bonferroni p,
    (T_det - T_E) - null; L=4 (T_det - T_E) - null."""
    ref={r['T0']:r for r in load(C5/'analysis/referee_stats_aend4.json')['rows']}
    r4={r['T0']:r for r in load(FU/'analysis_4x4/followups_4x4.json')['rows'] if not r['crossover'] and r['gap']==2.8 and r['tau']==4.}
    lines=[]
    for h in HIST:
        for k,T0 in enumerate(T0S):
            d=load(C5/f'coldlong/aend4_T{T0}/analysis/history_scaling_H0.1.json');i3=d['observable_names'].index('Wilson_3x3')
            res=d['results'][h];lp,le=res['log_stopped_vs_null']['estimate'][1],res['log_stopped_vs_null']['standard_error'][1]
            pd,pe=100*(np.exp(lp)-1),100*np.exp(lp)*le
            w,we=res['minus_null']['estimate'][i3],res['minus_null']['standard_error'][i3]
            R=ref[f'{T0:g}']['histories'][h];g=R['offset_minus_null_joint'];bp=R['global_test']['bonferroni_p']
            g4=r4[T0]['contrasts'][f'{h}-null']['T_det_minus_T_E']
            lines.append(f"{LAB[h] if k==0 else ''} & {T0:g} & ${pd:+.1f}({round(10*pe):d})$ & {pm(w,we,1e3,1)} & {pfmt(bp)} & {pm(*g)} & {pm(*g4)}\\\\")
        lines.append(r'\hline' if h!=HIST[-1] else '')
    body='\n'.join(x for x in lines if x)
    tex=r"""\begin{table*}[t]
\caption{\label{tab:significance}Departure of each history from the adiabatic null at $a_{\rm end}=4$ and $H(a_{\rm end})=0.1$.
At $L=5$ (16 history and 32 null vectors per $T_0$): the detector probability $P_\downarrow$ relative to the null, the centred
$3\times3$ Wilson loop minus the null (in units of $10^{-3}$), the Bonferroni-corrected $p$ of a Student-$t$ test over seven
observables, and $(T_{\rm det}-T_E)$ minus that of the null. At $L=4$ (64 history and 64 null vectors): $(T_{\rm det}-T_E)$ minus that
of the null. Errors are $1\sigma$ bootstrap errors with histories, null and calibration curve resampled independently.}
\begin{ruledtabular}
\begin{tabular}{lc rrrr r}
 & & \multicolumn{4}{c}{$L=5$} & \multicolumn{1}{c}{$L=4$}\\
history & $T_0$ & $P_\downarrow/P_\downarrow^{\rm null}-1$ [\%] & $\Delta W_{3\times3}$ [$10^{-3}$] & $p_{\rm Bonf}$ & $\Delta(T_{\rm det}-T_E)$ & $\Delta(T_{\rm det}-T_E)$\\
\hline
"""+body+r"""
\end{tabular}
\end{ruledtabular}
\end{table*}
"""
    (OUT/'significance.tex').write_text(tex);print(body)


def settings():
    """Table of the detector-setting scan (L=3 exact, L=4), as tab:gapscan4 of the current draft, regenerated."""
    g=load(RES/'exact_3x3_followups/gapscan.json')['rows'];R3={(x['gap_energy'],x['tau'],x['history']):x['T_det']-x['T_E'] for x in g
                                                                 if x['T0']==1.8 and x['coupling']==.08}
    r4={(r['gap'],r['tau']):r for r in load(FU/'analysis_4x4/followups_4x4.json')['rows'] if r['T0']==1.8 and not r['crossover']}
    lines=[]
    for t in [4.,8.]:
        for G in [1.4,2.1,2.8,3.5,4.2,5.6]:
            n3=R3[(G,t,'null')];r=r4[(G,t)];c=r['contrasts']
            f=lambda k:pm(*c[k]['T_det_minus_T_E'])
            lines.append(f"{G:g} & {t:g} & ${n3:+.3f}$ & {pm(*r['null']['T_det_minus_T_E'])} & {f('dark_energy-null')} & ${R3[(G,t,'matter')]-n3:+.3f}$ & {f('matter-null')}"
                         f" & ${R3[(G,t,'radiation')]-n3:+.3f}$ & {f('radiation-null')} & {f('radiation-matter')}\\\\")
        if t==4.:lines.append(r'\hline')
    tex=r"""\begin{table*}[t]
\caption{\label{tab:settings}Dependence on the detector settings at $T_0=1.8$, $a_{\rm end}=4$ and $H(a_{\rm end})=0.1$, for gap
$\Delta$ and window $\tau$ at coupling $\lambda=0.08$. Offset $T_{\rm det}-T_E$ of the adiabatic null, and $T_{\rm det}-T_E$ of each history
minus that of the null. $L=3$ is exact. $L=4$ uses 64 history vectors, 64 null vectors and a Gibbs curve of 128 vectors at
$(\Delta,\tau)=(2.8,4)$ and 64 otherwise, with $1\sigma$ bootstrap errors. The last column is radiation minus matter in $T_{\rm det}-T_E$
on the same vectors.}
\begin{ruledtabular}
\begin{tabular}{cc rr r rr rr r}
 & & \multicolumn{2}{c}{null} & \multicolumn{1}{c}{dark energy} & \multicolumn{2}{c}{matter} & \multicolumn{2}{c}{radiation} & \multicolumn{1}{c}{rad.\ $-$ mat.}\\
$\Delta$ & $\tau$ & $L=3$ & $L=4$ & $L=4$ & $L=3$ & $L=4$ & $L=3$ & $L=4$ & $L=4$\\
\hline
"""+'\n'.join(lines)+r"""
\end{tabular}
\end{ruledtabular}
\end{table*}
"""
    (OUT/'settings.tex').write_text(tex)


def cost():
    """Logical gate counts of the simulated circuits, stopped protocol, a_end = 4, H = 0.1 (gate_count.py)."""
    d=load(RES/'local_20261124/gate_count.json')['rows'];lines=[]
    for L in [3,4,5]:
        for k,h in enumerate(HIST):
            r=[x for x in d if x['L']==L and x['a_end']==4. and x['hubble']==.1 and x['history']==h][0]['stopped']
            lines.append(f"{L if k==0 else ''} & {r['qubits'] if k==0 else ''} & {LAB[h]} & {r['steps']} & {r['two_qubit_rotations']} & {r['CNOT_if_2_per_rotation']} & {r['two_qubit_depth']}\\\\")
        if L!=5:lines.append(r'\hline')
    tex=r"""\begin{table}[t]
\caption{\label{tab:cost}Logical gate counts of one stopped-protocol circuit at $a_{\rm end}=4$ and $H(a_{\rm end})=0.1$, with
$\delta t=0.04$ and the detector window $\tau=4$: Trotter steps, two-qubit rotations, CNOTs at two per rotation, and two-qubit
depth with nearest-neighbour connectivity. State preparation, routing and fault-tolerant compilation are not included. At $L=5$
a shot-noise error of 0.01 on $T_{\rm det}$ needs $0.5$--$1.5\times10^6$ shots per preparation.}
\begin{ruledtabular}
\begin{tabular}{cclrrrr}
$L$ & qubits & history & steps & 2q rot. & CNOT & 2q depth\\
\hline
"""+'\n'.join(lines)+r"""
\end{tabular}
\end{ruledtabular}
\end{table}
"""
    (OUT/'cost.tex').write_text(tex);print('\n'.join(lines))


if __name__=='__main__':
    significance();settings();cost()
