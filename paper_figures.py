"""Figures for the restructured paper (paper/skeleton). Style: paper_style.py from ite_epoqs (Computer Modern, Okabe-Ito).
Every number is read from results on disk; captions are kept in the .tex. Writes paper/skeleton/figures/*.pdf.

  python3 paper_figures.py [name ...]
"""
import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_style import OI

ROOT=Path(__file__).resolve().parent.parent;RES=ROOT/'results';OUT=ROOT/'paper/skeleton/figures';OUT.mkdir(parents=True,exist_ok=True)
C5=RES/'lenore_20261117/campaign_5x5_overnight';FU=RES/'lenore_followups_20261130'
HIST=['dark_energy','matter','radiation'];LAB={'dark_energy':'dark energy','matter':'matter','radiation':'radiation','null':'adiabatic null'}
COL={'dark_energy':OI[0],'matter':OI[1],'radiation':OI[2],'null':OI[6]};MK={'dark_energy':'o','matter':'s','radiation':'^','null':'*'}
EB=dict(ls='none',capsize=1.5,elinewidth=.8,ms=4)
plt.rcParams.update({'legend.frameon':False,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,
                     'lines.linewidth':1.2,'xtick.labelsize':8,'ytick.labelsize':8,'axes.labelsize':9})
COLW,FULLW=3.4,7.0


from matplotlib.lines import Line2D
def keys(hist,null=None):
    """Colour key (histories, optional null) + style key (line = L=3 exact, point = L=4)."""
    h=[Line2D([],[],color=COL[x],marker=MK[x],ls='none',ms=4,label=LAB[x]) for x in hist]
    if null:h=[Line2D([],[],color=COL['null'],marker='*',ls='none',ms=5,label=null)]+h
    return h+[Line2D([],[],color='0.3',lw=1,label=r'$L=3$, exact'),Line2D([],[],color='0.3',marker='o',ls='none',ms=3.5,label=r'$L=4$')]


def load(p):return json.loads(Path(p).read_text())


def save(fig,name):
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight',pad_inches=.02);plt.close(fig);print('wrote',name)


def rows4():return load(FU/'analysis_4x4/followups_4x4.json')['rows']


def fig_crossover():
    """(T_det - T_E) - null against H(a_c): L=3 exact (lines), L=4 (points), T0 = 1.8 and 1.1."""
    x3=load(RES/'exact_3x3_followups/crossover.json')['rows'];r4=rows4()
    fig,ax=plt.subplots(1,2,figsize=(COLW,1.9),sharey=True)
    for a,T0 in zip(ax,[1.8,1.1]):
        for k,h in enumerate(HIST):
            rr=sorted([r for r in x3 if r['T0']==T0 and r['history']==h],key=lambda r:r['H_cross'])
            a.plot([r['H_cross'] for r in rr],[r['gap_minus_null'] for r in rr],color=COL[h],marker=MK[h],ms=3,mfc='white',lw=1,label=f'{LAB[h]}, $L=3$')
            pts=[(r['crossover'],r['contrasts'][f'{h}-null']['T_det_minus_T_E']) for r in r4 if r['T0']==T0 and r['crossover']]
            a.errorbar([p[0]+.02*(k-1) for p in pts],[p[1][0] for p in pts],[p[1][1] for p in pts],color=COL[h],marker=MK[h],label=f'{LAB[h]}, $L=4$',**EB)
        a.axhline(0,color='0.5',lw=.6,ls='--');a.set_xlabel(r'$H(a_c)$');a.set_title(rf'$T_0={T0}$',fontsize=9);a.set_xticks([.1,.5,.85])
    ax[0].set_ylabel(r'$(T_{\rm det}-T_E)-{\rm null}$')
    fig.legend(handles=keys(HIST),ncol=5,loc='lower center',bbox_to_anchor=(.5,.95),fontsize=6,columnspacing=.7,handletextpad=.2)
    save(fig,'crossover')


def fig_settings():
    """Null offset and history - null against Delta at tau = 4, 8: L=3 exact (lines), L=4 (points), T0 = 1.8."""
    g=load(RES/'exact_3x3_followups/gapscan.json')['rows'];r4=[r for r in rows4() if r['T0']==1.8 and not r['crossover']]
    fig,ax=plt.subplots(1,2,figsize=(COLW,2.0),sharey=True)
    for a,tau in zip(ax,[4.,8.]):
        sel=lambda h:sorted([r for r in g if r['T0']==1.8 and r['history']==h and r['tau']==tau and r['coupling']==.08],key=lambda r:r['gap_energy'])
        nl=sel('null');D=[r['gap_energy'] for r in nl]
        a.plot(D,[r['gap'] for r in nl],color=COL['null'],lw=1,ls=':',label=r'null offset, $L=3$')
        q=sorted([r for r in r4 if r['tau']==tau],key=lambda r:r['gap'])
        a.errorbar([r['gap']-.06 for r in q],[r['null']['T_det_minus_T_E'][0] for r in q],[r['null']['T_det_minus_T_E'][1] for r in q],
                   color=COL['null'],marker='*',mfc='white',label=r'null offset, $L=4$',**EB)
        for k,h in enumerate(HIST):
            a.plot(D,[x['gap']-n['gap'] for x,n in zip(sel(h),nl)],color=COL[h],lw=1,label=f'{LAB[h]} $-$ null, $L=3$')
            a.errorbar([r['gap']+.06*k for r in q],[r['contrasts'][f'{h}-null']['T_det_minus_T_E'][0] for r in q],
                       [r['contrasts'][f'{h}-null']['T_det_minus_T_E'][1] for r in q],color=COL[h],marker=MK[h],label=f'{LAB[h]} $-$ null, $L=4$',**EB)
        a.axhline(0,color='0.5',lw=.6,ls='--');a.set_xlabel(r'detector gap $\Delta$');a.set_title(rf'$\tau={tau:g}$',fontsize=9)
    ax[0].set_ylabel(r'temperature difference')
    fig.legend(handles=keys([x for x in HIST],'null offset'),ncol=3,loc='lower center',bbox_to_anchor=(.5,.95),fontsize=6,columnspacing=.7,handletextpad=.2)
    save(fig,'settings')


def fig_decoupling():
    """(T_E, T_det) plane: rows L = 4, 5; columns T0 = 1.8, 1.4, 1.1; Delta = 2.8, tau = 4, a_end = 4, H = 0.1."""
    r4={r['T0']:r for r in rows4() if not r['crossover'] and r['gap']==2.8 and r['tau']==4.}
    fig,ax=plt.subplots(2,3,figsize=(FULLW*.62,3.6),sharex='col',sharey='col')
    for j,T0 in enumerate([1.8,1.4,1.1]):
        c=load(C5/f'analysis/detector_calibration_aend4_T{T0}_hybrid.json')
        src={4:dict(null=r4[T0]['null'],**r4[T0]['histories']),5:dict(null=c['null']['results']['state'],**c['hist']['results'])}
        for i,L in enumerate([4,5]):
            a=ax[i,j];pts={k:src[L][k] for k in ['null']+HIST}
            allp=[src[M][k] for M in (4,5) for k in ['null']+HIST];lo=min(min(p['T_E'][0],p['T_det'][0]) for p in allp)-.05
            hi=max(max(p['T_E'][0],p['T_det'][0]) for p in allp)+.05;a.set_xlim(lo,hi);a.set_ylim(lo,hi);a.set_aspect('equal')
            a.plot([lo,hi],[lo,hi],color='0.5',lw=.6,ls='--')
            for h in ['null']+HIST:
                p=pts[h];a.errorbar(p['T_E'][0],p['T_det'][0],xerr=p['T_E'][1],yerr=p['T_det'][1],color=COL[h],marker=MK[h],
                                    ms=6 if h=='null' else 4,label=LAB[h],**{k:v for k,v in EB.items() if k!='ms'})
            if i==0:a.set_title(rf'$T_0={T0}$',fontsize=9)
            if j==0:a.set_ylabel(rf'$L={L}$'+'\n'+r'$T_{\rm det}$')
            if i==1:a.set_xlabel(r'$T_E$')
    h,l=ax[0,0].get_legend_handles_labels();fig.legend(h,l,ncol=4,loc='lower center',bbox_to_anchor=(.5,.98),fontsize=7)
    fig.tight_layout(h_pad=.4,w_pad=.6);save(fig,'decoupling')


def fig_calibration():
    """Gibbs calibration curves beta_op^G(T) at L = 3 (exact), 4 (TPQ), 5 (hybrid), a_end = 4, Delta = 2.8, tau = 4, with 1/T;
    null and histories at T0 = 1.8 placed at (T_E, beta_op)."""
    from exact_3x3_followups import Setup,GRID
    from detector_calibration import load as dload,gibbs_curves
    fig,ax=plt.subplots(1,3,figsize=(FULLW,2.1),sharey=True)
    # L=3 exact
    r3=Setup().reader(4.);g3=[r for r in load(RES/'exact_3x3_followups/gapscan.json')['rows'] if r['T0']==1.8 and r['gap_energy']==2.8 and r['tau']==4. and r['coupling']==.08]
    cur={3:(np.array(GRID),np.array(r3['curve']['beta_op']),None)}
    pts={3:{r['history']:dict(T_E=[r['T_E'],0],beta_op=[r['beta_op'],0]) for r in g3}}
    # L=4 TPQ, 128 vectors, bootstrap band
    G=dload([FU/'gibbs_4x4_aend4/g2.8_t4']);n=len(next(v for k,v in G.items() if k.endswith('/norm')));rng=np.random.default_rng(3)
    T4,_,B4=gibbs_curves(G,np.arange(n),2.8);bs=np.array([gibbs_curves(G,rng.integers(0,n,n),2.8)[2] for _ in range(300)])
    cur[4]=(T4,B4,bs.std(0,ddof=1))
    r4=[r for r in rows4() if r['T0']==1.8 and not r['crossover'] and r['gap']==2.8 and r['tau']==4.][0]
    pts[4]=dict(null=r4['null'],**r4['histories'])
    # L=5 hybrid
    c=load(C5/'analysis/detector_calibration_aend4_T1.8_hybrid.json');g=c['gibbs']
    cur[5]=(np.array(g['temperatures']),np.array(g['beta_op']),np.array(g['beta_op_se']))
    pts[5]=dict(null=c['null']['results']['state'],**{h:c['hist']['results'][h] for h in HIST})
    for a,L in zip(ax,[3,4,5]):
        T,B,E=cur[L];k=(T>=.5)&(T<=2.4)
        a.plot(T[k],1/T[k],color='0.5',lw=.8,ls='--',label=r'$1/T$')
        a.plot(T[k],B[k],color='0.25',lw=1.2,label=r'Gibbs $\beta^G_{\rm op}(T)$')
        if E is not None:a.fill_between(T[k],(B-E)[k],(B+E)[k],color='0.25',alpha=.25,lw=0)
        for h in ['null']+HIST:
            q=pts[L][h];a.errorbar(q['T_E'][0],q['beta_op'][0],xerr=q['T_E'][1] or None,yerr=q['beta_op'][1] or None,color=COL[h],marker=MK[h],
                                   ms=6 if h=='null' else 4,label=LAB[h],**{x:v for x,v in EB.items() if x!='ms'})
        a.set_title(rf'$L={L}$',fontsize=9);a.set_xlabel(r'$T$ (curve), $T_E$ (points)');a.set_xlim(.5,1.9);a.set_ylim(.3,2.05)
    ax[0].set_ylabel(r'$\beta_{\rm op}$')
    h,l=ax[0].get_legend_handles_labels();fig.legend(h,l,ncol=6,loc='lower center',bbox_to_anchor=(.5,.96),fontsize=7)
    fig.tight_layout();save(fig,'calibration')


def l4_history_points(B=1000,seed=7):
    """L=4, a_end = 4, H = 0.1: P_down/P_down(null) - 1 [%] and Wilson_3x3 - null, bootstrap over history and null vectors."""
    from detector_calibration import load as dload
    rng=np.random.default_rng(seed);out={}
    names=load(FU/'null_4x4_aend4_T1.8_tau4/sector_adiabatic.json')['exact']['names'];iw=names.index('Wilson_3x3')
    for T0 in [1.8,1.4,1.1]:
        Hr=dload([FU/f'hist_4x4_aend4_T{T0:g}/H0.1']);nd=FU/(f'null_4x4_aend4_T{T0:g}'+('_tau4' if T0==1.8 else ''))
        N=dict(np.load(nd/'adiabatic_records.npz'));n,m=len(Hr['norm']),len(N['norm'])
        hi=[np.arange(n)]+[rng.integers(0,n,n) for _ in range(B)];ni=[np.arange(m)]+[rng.integers(0,m,m) for _ in range(B)]
        pn=np.array([N['stopped'][i,1].sum()/N['norm'][i].sum() for i in ni]);wn=np.array([N['obs'][i,iw].sum()/N['norm'][i].sum() for i in ni])
        for h in HIST:
            ph=np.array([Hr[f'{h}/stopped'][i,1].sum()/Hr['norm'][i].sum() for i in hi]);wh=np.array([Hr[f'{h}/obs'][i,iw].sum()/Hr['norm'][i].sum() for i in hi])
            r=100*(ph/pn-1);w=wh-wn;out[(T0,h)]=dict(P=(r[0],r[1:].std(ddof=1)),W=(w[0],w[1:].std(ddof=1)))
    return out


def fig_history():
    """(a) P_down relative to the null, (b) Wilson_3x3 - null, (c) T_E relative to the null; L=5 filled, L=4 open; a_end = 4, H = 0.1."""
    T0=[1.8,1.4,1.1];d={T:load(C5/f'coldlong/aend4_T{T}/analysis/history_scaling_H0.1.json') for T in T0};i3=d[1.8]['observable_names'].index('Wilson_3x3')
    p4=l4_history_points();r4={r['T0']:r for r in rows4() if not r['crossover'] and r['gap']==2.8 and r['tau']==4.}
    c5={T:load(C5/f'analysis/detector_calibration_aend4_T{T}_hybrid.json') for T in T0}
    fig,ax=plt.subplots(1,3,figsize=(FULLW,2.0))
    for k,h in enumerate(HIST):
        lp=np.array([d[T]['results'][h]['log_stopped_vs_null']['estimate'][1] for T in T0]);le=np.array([d[T]['results'][h]['log_stopped_vs_null']['standard_error'][1] for T in T0])
        ax[0].errorbar(np.array(T0)-.02,100*(np.exp(lp)-1),100*np.exp(lp)*le,color=COL[h],marker=MK[h],**EB)
        ax[0].errorbar(np.array(T0)+.02,[p4[(T,h)]['P'][0] for T in T0],[p4[(T,h)]['P'][1] for T in T0],color=COL[h],marker=MK[h],mfc='white',**EB)
        ax[1].errorbar(np.array(T0)-.02,[1e3*d[T]['results'][h]['minus_null']['estimate'][i3] for T in T0],[1e3*d[T]['results'][h]['minus_null']['standard_error'][i3] for T in T0],
                       color=COL[h],marker=MK[h],**EB)
        ax[1].errorbar(np.array(T0)+.02,[1e3*p4[(T,h)]['W'][0] for T in T0],[1e3*p4[(T,h)]['W'][1] for T in T0],color=COL[h],marker=MK[h],mfc='white',**EB)
        for L,src,dx,mf in [(5,lambda T:(c5[T]['hist']['results'][h]['T_E'],c5[T]['null']['results']['state']['T_E']),-.02,None),
                            (4,lambda T:(r4[T]['histories'][h]['T_E'],r4[T]['null']['T_E']),.02,'white')]:
            y=[];e=[]
            for T in T0:
                (a_,ae),(b_,be)=src(T);y.append(100*(a_/b_-1));e.append(100*a_/b_*np.hypot(ae/a_,be/b_))
            ax[2].errorbar(np.array(T0)+dx,y,e,color=COL[h],marker=MK[h],mfc=mf,**EB)
    for a,yl in zip(ax,[r'$P_\downarrow/P_\downarrow^{\rm null}-1$ (%)',r'$W_{3\times3}-{\rm null}$ [$10^{-3}$]',r'$T_E/T_E^{\rm null}-1$ (%)']):
        a.axhline(0,color='0.5',lw=.6,ls='--');a.set_xlabel(r'$T_0$');a.set_ylabel(yl);a.invert_xaxis();a.set_xticks(T0)
    for a,t in zip(ax,'abc'):a.set_title(f'({t})',loc='left',fontsize=8,pad=2)
    hd=[Line2D([],[],color=COL[x],marker=MK[x],ls='none',ms=4,label=LAB[x]) for x in HIST]+[
        Line2D([],[],color='0.3',marker='o',ls='none',ms=4,label=r'$L=5$'),Line2D([],[],color='0.3',marker='o',mfc='white',ls='none',ms=4,label=r'$L=4$')]
    fig.legend(handles=hd,ncol=5,loc='lower center',bbox_to_anchor=(.5,.96),fontsize=7);fig.tight_layout();save(fig,'history')
    return p4


def fig_prep():
    """(a) decay rate per plaquette of the TPQ success and E rho OQ matching probabilities against N; (b) relative error of beta_op
    times sqrt(samples) against T0, TPQ and E rho OQ at L = 3, 4 (shot-free)."""
    import matplotlib.ticker as mt
    pc=load(C5/'analysis/prep_cost.json')['rows'];CT,CE=OI[6],OI[3];TM={1.8:'o',1.4:'s',1.1:'^'}
    fig,ax=plt.subplots(1,2,figsize=(COLW,1.85))
    for T in [1.8,1.4,1.1]:
        tp=[r for r in pc if abs(r['T0']-T)<1e-9]
        ax[0].plot([r['plaquettes'] for r in tp],[r['ln_inv_p_per_plaquette'] for r in tp],color=CT,marker=TM[T],ms=3.5,lw=1)
        e4=load(RES/f'loranne_20261126/epoq_pmatch_4x4_T{T:g}.json')['results'][f'{T:g}'];pm,se=e4['p_match'],e4['standard_error']
        ax[0].errorbar([9,16],[2*next(r for r in tp if r['L']==3)['ln_inv_p_match_per_plaquette'],2*(-np.log(pm))/16],[0,2*se/pm/16],
                       color=CE,marker=TM[T],ms=3.5,lw=1,capsize=1.5,elinewidth=.8)
    ax[0].set_xlabel(r'plaquettes $N$');ax[0].set_xticks([9,16,25]);ax[0].set_ylabel('exponent per plaquette');ax[0].set_ylim(.4,.8)
    E=RES/'loranne_20261126/cold_epoq_tpq'
    def per_sample(f,m,n='beta_operational'):
        d=load(f);r=d['rows'][0][m];i=r['names'].index(n);se=(r['ci95'][1][i]-r['ci95'][0][i])/3.92
        N=d['sampled_pairs'] if m.startswith('EPoQ') else (d['config']['tpq'] if 'config' in d else sum(x['tpq'] for x in d['merged_from']))
        return abs(se/r['estimate'][i])*np.sqrt(N)
    src={3:{T:E/f'sampled_3x3_T{T:g}.json' for T in [1.8,1.4,1.1]},
         4:{1.8:RES/'lenore_20261117/statistics_4x4_magnetic_combined/large_thermal_4x4_magnetic_merged.json',1.1:RES/'epoq_4x4_T1.1/merged_final/large_thermal_4x4_magnetic_merged.json'}}
    for m,col in [('TPQ_exact',CT),('EPoQ_exact',CE)]:
        for L,ls in [(3,'-'),(4,'--')]:
            Ts=sorted(src[L]);ax[1].plot(Ts,[per_sample(src[L][T],m) for T in Ts],color=col,marker='.',ms=4,ls=ls,lw=1)
    ax[1].set_yscale('log');ax[1].set_xlabel(r'$T_0$');ax[1].set_xticks([1.1,1.4,1.8]);ax[1].set_ylabel(r'$\delta\beta_{\rm op}/\beta_{\rm op}\times\sqrt{n}$')
    for a,t in zip(ax,'ab'):a.set_title(f'({t})',loc='left',fontsize=8,pad=2)
    hd=[Line2D([],[],color=CT,lw=1,label='TPQ'),Line2D([],[],color=CE,lw=1,label=r'E$\rho$OQ')]+[Line2D([],[],color='0.4',marker=TM[T],ls='none',ms=3.5,label=rf'$T_0={T}$') for T in TM]+[
        Line2D([],[],color='0.4',lw=1,label=r'$L=3$'),Line2D([],[],color='0.4',lw=1,ls='--',label=r'$L=4$')]
    fig.legend(handles=hd,ncol=4,loc='lower center',bbox_to_anchor=(.5,.95),fontsize=6,columnspacing=.7,handletextpad=.3);fig.tight_layout(w_pad=2.5);save(fig,'prep')


def fig_rate():
    """(a) P_down relative to the null against H(a_end) at a_end = 2, T0 = 1.8: L = 4 (exact null, open) and 5 (filled);
    (b) T_det - T_E against H(a_end) at a_end = 4, T0 = 1.8: L = 3 exact (lines), L = 5 (points, 8 paired vectors)."""
    r4=load(RES/'local_20261120/rate_scan_4x4.json');Hs=[.1,.05,.025];d5={H:load(C5/f'analysis/history_scaling_H{H:g}.json') for H in [.1,.05]}
    ex=load(RES/'probe_configurations_3x3.json');[ex['rows'].extend(load(f)['rows']) for f in sorted(RES.glob('probe_configurations_3x3_slow_H*.json'))]
    sc=load(C5/'analysis/rate_scan_5x5_aend4_T1.8.json')
    fig,ax=plt.subplots(1,2,figsize=(FULLW*.62,2.0))
    pct=lambda ly,le:(100*(np.exp(np.array(ly))-1),100*np.exp(np.array(ly))*np.array(le))
    for k,h in enumerate(HIST):
        y,e=pct([r4['results'][f'{h}@{H:g}']['log_stopped_vs_null']['estimate'][1] for H in Hs],[r4['results'][f'{h}@{H:g}']['log_stopped_vs_null']['standard_error'][1] for H in Hs])
        ax[0].errorbar(np.array(Hs)*1.03,y,e,color=COL[h],marker=MK[h],mfc='white',lw=.8,**{x:v for x,v in EB.items() if x!='ls'})
        y,e=pct([d5[H]['results'][h]['log_stopped_vs_null']['estimate'][1] for H in d5],[d5[H]['results'][h]['log_stopped_vs_null']['standard_error'][1] for H in d5])
        ax[0].errorbar(np.array(list(d5))/1.03,y,e,color=COL[h],marker=MK[h],lw=.8,**{x:v for x,v in EB.items() if x!='ls'})
        rows=sorted([r for r in ex['rows'] if r['T0']==1.8 and r['history']==h],key=lambda r:r['H'])
        ax[1].plot([r['H'] for r in rows],[r['T_det']-r['T_E'] for r in rows],color=COL[h],lw=1)
        if h in sc['histories']:
            rr=sc['histories'][h]['rows']
            ax[1].errorbar([r['H']*(1+.05*(k-1)) for r in rr],[r['diff'][0] for r in rr],[r['total_error']['diff'] for r in rr],color=COL[h],marker=MK[h],**EB)
    ax[0].set_xscale('log');ax[0].set_xticks(Hs);ax[0].set_xticklabels(['0.1','0.05','0.025']);ax[0].minorticks_off();ax[0].set_xlim(.02,.12)
    ax[0].set_ylabel(r'$P_\downarrow/P_\downarrow^{\rm null}-1$ (%)');ax[0].set_title(r'(a) $a_{\rm end}=2$',loc='left',fontsize=8,pad=2)
    ax[1].set_xscale('log');ax[1].set_xticks([.003125,.0125,.05,.2]);ax[1].set_xticklabels(['0.003','0.0125','0.05','0.2']);ax[1].minorticks_off()
    ax[1].set_ylabel(r'$T_{\rm det}-T_E$');ax[1].set_title(r'(b) $a_{\rm end}=4$',loc='left',fontsize=8,pad=2)
    for a in ax:a.axhline(0,color='0.5',lw=.6,ls='--');a.set_xlabel(r'$H(a_{\rm end})$')
    hd=[Line2D([],[],color=COL[x],marker=MK[x],ls='none',ms=4,label=LAB[x]) for x in HIST]+[
        Line2D([],[],color='0.3',lw=1,label=r'$L=3$'),Line2D([],[],color='0.3',marker='o',mfc='white',ls='none',ms=4,label=r'$L=4$'),
        Line2D([],[],color='0.3',marker='o',ls='none',ms=4,label=r'$L=5$')]
    fig.legend(handles=hd,ncol=6,loc='lower center',bbox_to_anchor=(.5,.95),fontsize=6.5,columnspacing=.7,handletextpad=.3);fig.tight_layout();save(fig,'rate')


def restyled(fn,name):
    """Run an existing make_figures.py figure with this style (colours, markers, fonts, output folder)."""
    def run():
        import make_figures as m, paper_style
        m.COL.update(COL);m.COL['slow_matter']=OI[4];m.MK.update({k:MK[k] for k in HIST});m.INK=OI[6];m.GRID='0.85'
        plt.rcParams.update({'font.family':'serif','font.serif':['cmr10'],'mathtext.fontset':'cm','axes.formatter.use_mathtext':True,
                             'axes.unicode_minus':False,'font.size':9,'axes.grid':True,'grid.alpha':.25,'grid.linewidth':.6,'grid.color':'0.5',
                             'axes.edgecolor':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','lines.linewidth':1.2,'lines.markersize':4})
        m.save=lambda fig,n,cap:(fig.tight_layout(),save(fig,name))
        getattr(m,fn)()
    return run


FIGS={'calibration':fig_calibration,'crossover':fig_crossover,'settings':fig_settings,'decoupling':fig_decoupling,
      'prep':fig_prep,'cold':restyled('fig_cold','cold'),'history':fig_history,
      'exact_TE':restyled('fig_exact_TE','exact_TE'),'rate':fig_rate,'turnover':restyled('fig_rate_turnover','turnover'),
      'trajectory':restyled('fig_trajectory','trajectory')}
if __name__=='__main__':
    for n in (sys.argv[1:] or FIGS):FIGS[n]()
