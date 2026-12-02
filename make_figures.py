"""Draft paper figures from results already on disk (no simulation). Writes paper/figures/fig*.pdf and .png.

Every number plotted is read from the JSON outputs listed in FILES; nothing is typed in by hand except the
EρOQ 4x4 sampler values, which are read from results/loranne_20261126. Captions with the plot-contract items
(docs/VALIDATION.md E) are written to paper/figures/CAPTIONS.md.
  python3 make_figures.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT=Path(__file__).resolve().parent.parent;RES=ROOT/'results';OUT=ROOT/'paper/figures';OUT.mkdir(parents=True,exist_ok=True)
C5=RES/'lenore_20261117/campaign_5x5_overnight'
HIST=['dark_energy','matter','radiation'];LABEL={'dark_energy':'dark energy','matter':'matter','radiation':'radiation','slow_matter':'slow matter (control)'}
# dataviz reference palette, categorical slots 1-3 in fixed order; marker shape is the secondary encoding
COL={'dark_energy':'#257de0','matter':'#f47230','radiation':'#00b894','slow_matter':'#6b6b6b'}
MK={'dark_energy':'o','matter':'s','radiation':'^','slow_matter':'D'}
INK='#1f1f1f';GRID='#d9d9d9'
plt.rcParams.update({'font.size':9,'axes.edgecolor':'#9c9c9c','axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
                     'axes.grid':True,'grid.color':GRID,'grid.linewidth':.5,'axes.spines.top':False,'axes.spines.right':False,
                     'lines.linewidth':2,'lines.markersize':6,'legend.frameon':False,'savefig.dpi':200})
CAP=[]


def load(p):return json.loads(Path(p).read_text())


def save(fig,name,caption):
    fig.tight_layout();fig.savefig(OUT/f'{name}.pdf');fig.savefig(OUT/f'{name}.png');plt.close(fig);CAP.append(f'## {name}\n\n{caption}\n')


def pct(ly,le):
    """ln P(history) - ln P(null) -> ratio P(history)/P(null) - 1 in percent, delta-method error."""
    ly,le=np.asarray(ly),np.asarray(le);return 100*(np.exp(ly)-1),100*np.exp(ly)*le


def fig_T0_scan():
    T0=[1.8,1.4,1.1];d={T:load(C5/f'coldlong/aend4_T{T}/analysis/history_scaling_H0.1.json') for T in T0}
    i3=d[1.8]['observable_names'].index('Wilson_3x3')
    eth={1.8:load(C5/'eth_4x4_T1.8_a4/eth_check.json'),1.1:load(C5/'eth_4x4_T1.1_a4/eth_check.json')}
    fig,ax=plt.subplots(1,2,figsize=(7,3))
    for h in HIST:
        y,e=pct([d[T]['results'][h]['log_stopped_vs_null']['estimate'][1] for T in T0],[d[T]['results'][h]['log_stopped_vs_null']['standard_error'][1] for T in T0])
        ax[0].errorbar(T0,y,e,color=COL[h],marker=MK[h],capsize=2,label=LABEL[h])
        y=[d[T]['results'][h]['minus_null']['estimate'][i3] for T in T0];e=[d[T]['results'][h]['minus_null']['standard_error'][i3] for T in T0]
        ax[1].errorbar(T0,y,e,color=COL[h],marker=MK[h],capsize=2,zorder=2)
        n=eth[1.8]['names'].index('Wilson_3x3')
        ax[1].plot([T+.03 for T in eth],[eth[T]['histories'][h]['now'][n]-eth[T]['null']['obs'][n] for T in eth],ls='none',marker=MK[h],mfc='white',mec=COL[h],mew=1.5,zorder=3)
    for a in ax:a.axhline(0,color='#9c9c9c',lw=1);a.set_xlabel('initial temperature $T_0$');a.invert_xaxis()
    ax[0].set_ylabel(r'$P_\downarrow$(history) / $P_\downarrow$(null) $-$ 1  [%]');ax[1].set_ylabel(r'$W_{3\times3}$ (history) $-$ null')
    from matplotlib.lines import Line2D
    ax[0].legend(fontsize=7)
    ax[1].legend(handles=[Line2D([],[],color='#6b6b6b',marker='o',ls='-',label='5x5, function-based null'),
                          Line2D([],[],color='#6b6b6b',marker='o',mfc='white',ls='none',mew=1.5,label='4x4, exact null')],fontsize=7,loc='lower left')
    v={T:d[T]['vectors'] for T in T0}
    save(fig,'fig1_T0_scan',f"""5x5 open Z2 patch, expansion to a_end = 4 at matched H(a_end) = 0.1, stopped detector protocol (gap 2.8, coupling
0.08, tau = 4, plaquette probe, dt = 0.04). (a) Detector down-transition probability relative to the function-based
adiabatic null: an operational finite-window quantity, not a temperature. (b) Centred 3x3 Wilson loop minus the null.
Filled: 5x5 TPQ histories minus the 5x5 function-based null; history/null vectors {', '.join(f'T0={T}: {v[T]["history"]}/{v[T]["null"]}' for T in T0)}.
Errors: 1 sigma bootstrap over vectors, history and null independent (added in quadrature); pointwise, coverage not
validated; TPQ noise per vector ~exp(-S/2) is large at T0 = 1.1, where the bootstrap over few vectors underestimates
it. The null's probe-noise model error (0.0001-0.0006 at a_end = 2) is not included. Open (offset in T0 for visibility): exact 4x4 adiabatic null,
histories from 32 (T0 = 1.8) and 64 (T0 = 1.1) TPQ vectors, no error shown (not stored). Not an equal-resource
comparison.""")


def fig_rate():
    fig,ax=plt.subplots(1,2,figsize=(7,3),sharey=True)
    r4=load(RES/'local_20261120/rate_scan_4x4.json');Hs=[.1,.05,.025]
    for h in HIST:
        y,e=pct([r4['results'][f'{h}@{H:g}']['log_stopped_vs_null']['estimate'][1] for H in Hs],[r4['results'][f'{h}@{H:g}']['log_stopped_vs_null']['standard_error'][1] for H in Hs])
        ax[0].errorbar(Hs,y,e,color=COL[h],marker=MK[h],capsize=2,label=LABEL[h])
        d5={H:load(C5/f'analysis/history_scaling_H{H:g}.json') for H in [.1,.05]}
        y,e=pct([d5[H]['results'][h]['log_stopped_vs_null']['estimate'][1] for H in d5],[d5[H]['results'][h]['log_stopped_vs_null']['standard_error'][1] for H in d5])
        ax[1].errorbar(list(d5),y,e,color=COL[h],marker=MK[h],capsize=2,label=LABEL[h])
    for a,t in zip(ax,['4x4, exact adiabatic null','5x5, function-based null']):
        a.axhline(0,color='#9c9c9c',lw=1);a.set_xscale('log');a.set_xticks([.025,.05,.1]);a.set_xticklabels(['0.025','0.05','0.1']);a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter());a.set_xlim(.02,.12);a.set_xlabel(r'$H(a_{\rm end})$');a.set_title(t,fontsize=9)
    ax[0].set_ylabel(r'$P_\downarrow$(history) / $P_\downarrow$(null) $-$ 1  [%]');ax[1].legend(fontsize=7)
    v5=load(C5/'analysis/history_scaling_H0.1.json')['vectors'];v5b=load(C5/'analysis/history_scaling_H0.05.json')['vectors']
    save(fig,'fig2_rate',f"""Rate dependence of the detector departure, T0 = 1.8, a_end = 2, stopped protocol (settings as Fig. 1).
4x4: {r4['vectors']['history']} TPQ history vectors per rate (one run each) against the exact adiabatic null ({r4['vectors']['null']} vectors);
5x5: {v5['history']} / {v5b['history']} history vectors at H = 0.1 / 0.05 against the function-based null ({v5b['null']} vectors).
1 sigma bootstrap errors, pointwise, coverage not validated. The rates share TPQ vectors (4x4: the same 56 at every rate;
5x5: the 8 vectors at H = 0.05 have the seeds of 8 of the 16 at H = 0.1), but the errors shown are per point and do not
use this pairing (the paired comparison is in the text). Operational finite-window quantity.""")


def fig_exact_TE():
    sets=[('eth_4x4_20261122','(1.8, 2)'),('eth_4x4_T1.1_a2','(1.1, 2)'),('eth_4x4_T1.8_a4','(1.8, 4)'),('eth_4x4_T1.1_a4','(1.1, 4)')]
    fig,ax=plt.subplots(figsize=(4.5,3));x=np.arange(len(sets));off={'dark_energy':-.18,'slow_matter':-.06,'matter':.06,'radiation':.18};nv=[]
    for j,(f,_) in enumerate(sets):
        d=load(C5/f/'eth_check.json');t0=d['null']['T_energy'];nv.append(d['config']['vectors'])
        for h in ['dark_energy','slow_matter','matter','radiation']:
            ax.plot(j+off[h],100*(d['histories'][h]['T_energy']/t0-1),ls='none',marker=MK[h],color=COL[h],label=LABEL[h] if j==0 else None)
    ax.axhline(0,color='#9c9c9c',lw=1);ax.set_xticks(x);ax.set_xticklabels([s for _,s in sets]);ax.set_xlabel(r'$(T_0,\ a_{\rm end})$')
    ax.set_ylabel(r'$T_E$(history) / $T_E$(adiabatic null) $- 1$  [%]');ax.legend(fontsize=7)
    save(fig,'fig3_exact_TE',f"""Exact 4x4 (eth_check.py): energy-matched temperature at the end of the expansion, relative to the exact adiabatic
(level-by-level) null, H(a_end) = 0.1; slow matter is the matter history at H(a_end) = 0.0125. T_E is the temperature of the
Gibbs state of H(a_end) with the same energy: an energy-matched reference, not a detector reading. The null is exact;
histories use {', '.join(map(str,nv))} TPQ vectors (left to right); no sampling error is stored, so none is shown.""")


def fig_calibration():
    c=load(C5/'analysis/detector_calibration_H0.1.json');g=c['gibbs'];T=np.array(g['temperatures'])
    fig,ax=plt.subplots(figsize=(4.5,3.2))
    ax.errorbar(T,g['beta_op'],g['beta_op_se'],color='#6b6b6b',marker='.',capsize=2,label=f'static Gibbs, frozen H(a_end) ({g["vectors"]} vectors)')
    ax.plot(T,1/T,color='#9c9c9c',lw=1,ls='--',label=r'$1/T$')
    r=c['null']['results']['state'];ax.errorbar(r['T_E'][0],r['beta_op'][0],xerr=r['T_E'][1],yerr=r['beta_op'][1],ls='none',marker='*',ms=9,color=INK,label='adiabatic null')
    for h in HIST:
        r=c['hist']['results'][h];ax.errorbar(r['T_E'][0],r['beta_op'][0],xerr=r['T_E'][1],yerr=r['beta_op'][1],ls='none',marker=MK[h],color=COL[h],capsize=2,label=LABEL[h])
    ax.set_xlabel(r'temperature (curve) / energy-matched $T_E$ (points)');ax.set_ylabel(r'$\beta_{\rm op}=\ln(P_\downarrow/P_\uparrow)/\Delta$');ax.legend(fontsize=6.5)
    save(fig,'fig4_calibration',f"""5x5 detector calibration, a_end = 2, H(a_end) = 0.1, stopped protocol (settings as Fig. 1). Curve: the same detector circuit
on static Gibbs states of the frozen H(a_end) ({g['vectors']} TPQ vectors per T), the calibration beta_op^G(T); the dashed line is 1/T,
showing the finite-window bias. Points: null ({c['null']['vectors']} vectors) and histories ({c['hist']['vectors']} vectors) placed at their
energy-matched T_E. A state thermal at its energy would lie on the curve; points below it read hotter than T_E. Inverting
the curve gives T_det - T_E = {', '.join(f"{LABEL[h]} {c['hist']['results'][h]['T_det_minus_T_E'][0]:+.3f}({1000*c['hist']['results'][h]['T_det_minus_T_E'][1]:.0f})" for h in HIST)};
null {c['null']['results']['state']['T_det_minus_T_E'][0]:+.3f}({1000*c['null']['results']['state']['T_det_minus_T_E'][1]:.0f}). 1 sigma bootstrap, pointwise, coverage not validated.""")


def fig_prep():
    pc=load(RES/'lenore_20261117/campaign_5x5_overnight/analysis/prep_cost.json')['rows']
    ep={3:load(RES/'loranne_20261126/epoq_pmatch_3x3.json')['results']}
    fig,ax=plt.subplots(1,3,figsize=(7,2.8),sharey=True)
    for k,T in enumerate([1.8,1.4,1.1]):
        a=ax[k];tp=[r for r in pc if abs(r['T0']-T)<1e-9]
        a.plot([r['plaquettes'] for r in tp],[r['ln_inv_p_per_plaquette'] for r in tp],color=COL['dark_energy'],marker='o',label='TPQ filter: $\\ln(1/p_{\\rm succ})/N$')
        xs=[9];ys=[2*next(r for r in tp if r['L']==3)['ln_inv_p_match_per_plaquette']];es=[0]
        e4=load(RES/f'loranne_20261126/epoq_pmatch_4x4_T{T:g}.json')['results'][f'{T:g}'];pm,se=e4['p_match'],e4['standard_error']
        xs.append(16);ys.append(2*(-np.log(pm))/16);es.append(2*se/pm/16)
        a.errorbar(xs,ys,es,color=COL['matter'],marker='s',capsize=2,label='E$\\rho$OQ: $2\\ln(1/p_{\\rm match})/N$')
        a.set_title(f'$T_0$ = {T}',fontsize=9);a.set_xlabel('plaquettes $N$');a.set_xticks([9,16,25])
    ax[0].set_ylabel('exponent per plaquette');ax[0].legend(fontsize=6.5,loc='lower left');ax[0].set_ylim(0,.8)
    save(fig,'fig5_prep_rates',"""Measured decay rates per plaquette of the TPQ filter success probability p_succ = Tr e^{-(H-E0)/T0}/d (exact at 3x3; from the
recorded TPQ norms at 4x4 and 5x5) and of twice the EρOQ endpoint-matching rate (EρOQ shot overhead ~ 1/p_match^2; exact
continuum-time value at 3x3, magnetic-basis sampler with M = 16 slices and 16384 pairs at 4x4). These are success and matching
probabilities only, not an end-to-end resource comparison: circuit depth, gate synthesis and hardware cost models are not
included. Errors 1 sigma (EρOQ: standard error over 256 independent chains; the 3x3 sampler check suggests these may be low
by about 1.3x). TPQ errors are below the marker size.""")


def fig_cold():
    E=RES/'loranne_20261126/cold_epoq_tpq';fig,ax=plt.subplots(1,2,figsize=(7,2.9));obs=['Wilson_2x2','beta_operational']
    def per_sample(f,m,n):
        d=load(f);r=d['rows'][0][m];i=r['names'].index(n);se=(r['ci95'][1][i]-r['ci95'][0][i])/3.92
        N=d['sampled_pairs'] if m.startswith('EPoQ') else (d['config']['tpq'] if 'config' in d else sum(x['tpq'] for x in d['merged_from']))
        return abs(se/r['estimate'][i])*np.sqrt(N)
    src={3:{T:E/f'sampled_3x3_T{T:g}.json' for T in [1.8,1.4,1.1]},
         4:{1.8:RES/'lenore_20261117/statistics_4x4_magnetic_combined/large_thermal_4x4_magnetic_merged.json',1.1:RES/'epoq_4x4_T1.1/merged_final/large_thermal_4x4_magnetic_merged.json'}}
    for a,n in zip(ax,obs):
        for m,col in [('TPQ_exact',COL['dark_energy']),('EPoQ_exact',COL['matter'])]:
            for L,mk,ls in [(3,'o','-'),(4,'s','--')]:
                Ts=sorted(src[L]);a.plot(Ts,[per_sample(src[L][T],m,n) for T in Ts],color=col,marker=mk,ls=ls,label=f"{m.split('_')[0].replace('EPoQ','E$\\rho$OQ')}, {L}x{L}")
        a.set_yscale('log');a.set_xlabel(r'$T_0$');a.set_xticks([1.1,1.4,1.8]);a.set_title({'Wilson_2x2':r'$W_{2\times2}$','beta_operational':r'$\beta_{\rm op}$'}[n],fontsize=9)
    ax[0].set_ylabel(r'relative error $\times\sqrt{\rm samples}$');ax[1].legend(fontsize=6.5,loc='center right')
    save(fig,'fig7_cold_estimators',"""Statistical cost of TPQ and EρOQ at low temperature: relative standard error times the square root of the number of samples
(TPQ vectors or EρOQ pairs), matter history of large_thermal.py (H0 = 0.2, detector window 0.5-1.5), shot-free readout. 3x3: 256 vectors and
4096 pairs at each T0, all within 2.5 sigma of the exact Gibbs (TPQ) or M = 16 slice (EρOQ) values. 4x4: 1024 vectors / 16384 pairs at
T0 = 1.8, 896 / 45056 (279 matching endpoints) at T0 = 1.1; no exact reference. Errors from 95% bootstrap intervals / 3.92.
Samples are not equal-cost on hardware; this is not a cost comparison.""")


def fig_decoupling():
    T0=[1.8,1.4,1.1];fig,ax=plt.subplots(1,3,figsize=(7,2.8),sharex=True,sharey=True);cfg=[]
    for k,T in enumerate(T0):
        c=load(C5/f'analysis/detector_calibration_aend4_T{T}_hybrid.json');a=ax[k];cfg.append((T,c['hist']['vectors'],c['null']['vectors'],c['gibbs']['vectors']))
        a.plot([.55,1.25],[.55,1.25],color='#9c9c9c',lw=1,ls='--')
        r=c['null']['results']['state']
        if np.isfinite(r['T_det'][0]) and np.isfinite(r['T_E'][0]):
            a.errorbar(r['T_E'][0],r['T_det'][0],xerr=r['T_E'][1],yerr=r['T_det'][1],ls='none',marker='*',ms=9,color=INK,label='adiabatic null')
        for h in HIST:
            r=c['hist']['results'][h]
            a.errorbar(r['T_E'][0],r['T_det'][0],xerr=r['T_E'][1],yerr=r['T_det'][1],ls='none',marker=MK[h],color=COL[h],capsize=2,label=LABEL[h]+', $H$ = 0.1')
            if 'hist2' in c:
                q=c['hist2']['results'][h]
                a.plot([r['T_E'][0],q['T_E'][0]],[r['T_det'][0],q['T_det'][0]],color=COL[h],lw=.8,alpha=.6,zorder=1)
                a.errorbar(q['T_E'][0],q['T_det'][0],xerr=q['T_E'][1],yerr=q['T_det'][1],ls='none',marker=MK[h],mfc='white',mec=COL[h],mew=1.5,color=COL[h],capsize=2,
                           label=LABEL[h]+', $H$ = 0.05' if k==0 else None)
        a.set_title(f'$T_0$ = {T}',fontsize=9);a.set_xlabel(r'energy-matched $T_E$');a.set_xlim(.55,1.25);a.set_ylim(.55,1.25)
    ax[0].set_ylabel(r'detector temperature $T_{\rm det}$');ax[2].legend(*ax[0].get_legend_handles_labels(),fontsize=5.5,loc='lower right',ncol=1,handletextpad=.3,borderaxespad=.3)
    save(fig,'fig6_decoupling',f"""5x5, expansion to a_end = 4 at H(a_end) = 0.1, stopped protocol (settings as Fig. 1). T_det is the operational
beta_op converted to a temperature through the static Gibbs calibration of the frozen H(4): the hybrid reference (120 exact
low levels plus 8 TPQ vectors on their complement, gibbs_lowlevel.py) at T = 0.55-1.6, which contains every point shown; the TPQ
reference (gibbs_aend4, {cfg[0][3]} vectors) is spliced on only above T = 1.6. Linear interpolation, no extrapolation. T_E is the temperature of the Gibbs state with the same energy, from
the same curve. Dashed: T_det = T_E, where a thermal state would lie. Filled: H(a_end) = 0.1; open: H(a_end) = 0.05 (8 vectors per T0,
the same seeds as 8 of the H = 0.1 vectors), joined to the H = 0.1 point of the same history. Slower rates at T0 = 1.8: Fig. 8. History / null vectors at H = 0.1:
{', '.join(f'T0={T}: {h}/{n}' for T,h,n,_ in cfg)}.
Errors: 1 sigma bootstrap, histories, null and Gibbs curve resampled independently for T_det (the hybrid part by Gaussian
replicates of its quoted errors, which come from 8 rest vectors and may be low); the T_E error includes the Gibbs curve error in the same way. Pointwise, coverage not validated. The
history contrasts on the same vectors (in the text) have smaller errors than the points shown.""")


def fig_rate_turnover():
    ex=load(RES/'probe_configurations_3x3.json');[ex['rows'].extend(load(f)['rows']) for f in sorted(RES.glob('probe_configurations_3x3_slow_H*.json'))];sc=load(C5/'analysis/rate_scan_5x5_aend4_T1.8.json')
    fig,ax=plt.subplots(1,2,figsize=(6,2.6),sharey=True)
    for h in HIST:
        rows=sorted([r for r in ex['rows'] if r['T0']==1.8 and r['history']==h],key=lambda r:r['H'])
        ax[0].plot([r['H'] for r in rows],[r['T_det']-r['T_E'] for r in rows],color=COL[h],marker=MK[h],ms=4,lw=1.2,label=LABEL[h])
        if h in sc['histories']:
            rr=sc['histories'][h]['rows']
            ax[1].errorbar([r['H']*{'matter':.96,'radiation':1.04}.get(h,1) for r in rr],[r['diff'][0] for r in rr],yerr=[r['total_error']['diff'] for r in rr],color=COL[h],marker=MK[h],ms=4,lw=1.2,capsize=2,label=LABEL[h])
    for a,t in zip(ax,['3x3, exact','5x5, TPQ (8 paired vectors)']):
        a.set_xscale('log');a.axhline(0,color='#9c9c9c',lw=1,ls='--');a.set_xlabel(r'$H(a_{\rm end})$');a.set_title(t,fontsize=9)
        a.set_xticks([.003125,.00625,.0125,.025,.05,.1,.2]);a.set_xticklabels(['0.0031','0.0063','0.0125','0.025','0.05','0.1','0.2'],fontsize=6);a.set_xlim(.0027,.23);a.minorticks_off()
    ax[0].set_ylabel(r'$T_{\rm det}-T_E$');ax[0].legend(fontsize=6.5,loc='lower left')
    n={h:len(v['seeds']) for h,v in sc['histories'].items()}
    save(fig,'fig8_rate_turnover',f"""T_det - T_E against the final rate H(a_end) at T0 = 1.8, a_end = 4, stopped protocol. Left: exact 3x3 (probe_configurations_exact.py),
both temperatures inverted on exact Gibbs curves of H(4). Right: 5x5, TPQ vectors with the same seeds at every rate ({', '.join(f'{h.replace("_"," ")} {k}' for h,k in n.items())}),
inverted on the hybrid/TPQ Gibbs curve (rate_scan_5x5.py); errors 1 sigma, bootstrap over vectors and Gibbs curve resampled
independently (the curve part is <= 0.004 here, and its hybrid part comes from 8 rest vectors, so it may be low). Neighbouring 5x5 points share
seeds; the paired differences in the text have smaller errors than the points suggest. Lines join points of one history and are not fits; 5x5 matter and radiation are offset by -4% and +4% in H for legibility.""")


def fig_trajectory():
    t=load(RES/'exact_3x3_followups/trajectory.json')['rows'];T0=1.8
    t5=load(RES/'lenore_followups_20261130/trajectory_5x5_T1.8.json')
    nul=sorted([r for r in t if r['T0']==T0 and r['history']=='null'],key=lambda r:r['a']);A=[r['a'] for r in nul]
    fig,ax=plt.subplots(1,3,figsize=(7,2.6),sharey=True)
    for a,h in zip(ax,HIST):
        a.plot(A,[T0/x for x in A],color='#9c9c9c',lw=1,ls=':',label=r'$T_0/a$')
        a.plot(A,[r['T_S'] for r in nul],color='#9c9c9c',lw=1,ls='--',label=r'isentrope $T_S$')
        a.plot(A,[r['T_det'] for r in nul],color=INK,lw=1,marker='*',ms=5,label=r'null $T_{\rm det}$')
        for H,fill in [(.1,True),(.0125,False)]:
            rr=sorted([r for r in t if r['T0']==T0 and r['history']==h and r.get('H_end')==H],key=lambda r:r['a'])
            kw=dict(color=COL[h],marker=MK[h],ms=4) if fill else dict(color=COL[h],marker=MK[h],ms=4,mfc='white',mew=1.2,lw=.8)
            a.plot([r['a'] for r in rr],[r['T_det'] for r in rr],label=rf'$T_{{\rm det}}$, $H$ = {H:g}',**kw)
            if fill:a.plot([r['a'] for r in rr],[r['T_E'] for r in rr],color=COL[h],lw=1.2,ls='--',label=r'$T_E$, $H$ = 0.1')
        x5=t5['histories'][h];A5=sorted(float(k) for k in x5)
        a.errorbar([v+.04 for v in A5],[x5[f'{v:g}']['T_det'][0] for v in A5],yerr=[x5[f'{v:g}']['T_det'][1] for v in A5],color=COL[h],marker='D',ms=4.5,
                   mfc=COL[h],mec='black',mew=.7,lw=0,elinewidth=1,capsize=1.5,ecolor='black',zorder=5,label=r'$L=5$ $T_{\rm det}$, $H$ = 0.1')
        N5=sorted(float(k) for k in t5['null'])
        a.errorbar([v+.04 for v in N5],[t5['null'][f'{v:g}']['T_det'][0] for v in N5],yerr=[t5['null'][f'{v:g}']['T_det'][1] for v in N5],color=INK,marker='*',ms=8,
                   mfc='white',mec='black',mew=.8,lw=0,elinewidth=1,capsize=1.5,zorder=5,label=r'$L=5$ null $T_{\rm det}$')
        a.axvline(1.37,color=GRID,lw=1);a.set_title(LABEL[h],fontsize=9);a.set_xlabel('scale factor $a$')
    ax[0].set_ylabel('temperature');ax[0].legend(fontsize=5,loc='upper right')
    save(fig,'fig9_trajectory',f"""Exact 3x3, T0 = {T0}, stopped detector protocol (gap 2.8, coupling 0.08, window 4) applied at each a on the
frozen H(a) (exact_3x3_followups.py trajectory). Each history is evolved once from a = 1 and read at every a shown; filled: H(a_end = 4) = 0.1,
open: H(a_end) = 0.0125. T_det inverted on the exact Gibbs beta_op curve of H(a) (monotone high-T branch; at a = 1 the state is Gibbs and
T_det = T0 by construction), T_E on the exact Gibbs energy curve. Black stars: T_det of the sector-resolved adiabatic null at the same a (its
T_E equals T_S to 0.014 here and is not drawn). Dashed grey: isentrope T_S (Gibbs state of H(a) with the initial entropy); dotted grey: T0/a.
Colour and marker give the history; line styles as in the left legend. Vertical line: bulk crossover a_c = 1.37. Lines join points and are not fits. No sampling error (exact states); inversion is linear on a
0.05 grid. Filled diamonds with black edges and error bars (shifted right by 0.04 for legibility): L = 5 T_det of the same histories at H(a_end) = 0.1, read at
a = 1.5, 2, 3, 4 on 8 TPQ vectors (the same vectors at every a) with a TPQ Gibbs curve of H(a) per a (trajectory_5x5.py); open stars: L = 5
function-based null, a = 2 (16 vectors) and a = 4 (32 vectors). Bootstrap 1 sigma. T0 = 1.4 and 1.1 are in the text (L = 3 only).""")


def fig_gapscan():
    g=load(RES/'exact_3x3_followups/gapscan.json')['rows'];T0=1.8
    fig,ax=plt.subplots(1,2,figsize=(6,2.6),sharey=True)
    for a,tau in zip(ax,[4.,8.]):
        sel=lambda h:sorted([r for r in g if r['T0']==T0 and r['history']==h and r['tau']==tau and r['coupling']==.08],key=lambda r:r['gap_energy'])
        nl=sel('null');D=[r['gap_energy'] for r in nl]
        a.plot(D,[r['gap'] for r in nl],color=INK,lw=1,marker='*',ms=6,label=r'null $T_{\rm det}-T_E$')
        for h in HIST:a.plot(D,[x['gap']-n['gap'] for x,n in zip(sel(h),nl)],color=COL[h],marker=MK[h],ms=4,lw=1.2,label=LABEL[h]+' $-$ null')
        a.axhline(0,color='#9c9c9c',lw=1,ls='--');a.axvline(2.8,color=GRID,lw=1);a.set_xlabel(r'detector gap $\Delta$');a.set_title(rf'window $\tau$ = {tau:g}',fontsize=9)
    ax[0].set_ylabel('temperature difference');ax[0].legend(fontsize=6,loc='upper left')
    save(fig,'fig10_gapscan',f"""Exact 3x3, T0 = {T0}, a_end = 4, H(a_end) = 0.1: dependence on the detector settings (exact_3x3_followups.py gapscan).
Black: T_det - T_E of the adiabatic null; coloured: (T_det - T_E) of each history minus that of the null. Coupling 0.08; halving it to
0.04 at gap 2.8, window 4 changes no entry by more than 0.001. Each setting has its own exact Gibbs curve of H(4); every curve is monotone
on T = 0.30-2.60. Vertical line: production gap 2.8. Lines join points and are not fits. No sampling error. T0 = 1.4 and 1.1 are in the text.""")


if __name__=='__main__':
    for f in [fig_T0_scan,fig_rate,fig_exact_TE,fig_calibration,fig_prep,fig_decoupling,fig_cold,fig_rate_turnover,fig_trajectory,fig_gapscan]:f()
    (OUT/'CAPTIONS.md').write_text('# Draft figure captions (plot contract, docs/VALIDATION.md E)\n\nGenerated by `research/make_figures.py`.\n\n'+'\n'.join(CAP))
    print('wrote',sorted(p.name for p in OUT.glob('*.pdf')))
