"""Plot actual open-path EPoQ and TPQ with explicit uncertainty provenance."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
small=json.loads((root/'thermal_comparison_3x3.json').read_text())
mag=json.loads((root/'magnetic_epoq_3x3.json').read_text())
row=next(r for r in small['rows'] if r['H0']==.2)
series=[('EPoQ electric\n8192 iid pairs',row['estimators']['EPoQ_iid_oracle_shot_measurement'],'tab:orange'),
        ('EPoQ magnetic\n32 chains × 256 pairs',mag['rows'][-1]['summary'],'tab:green'),
        ('TPQ\n128 independent vectors',row['estimators']['TPQ_shot_measurement'],'tab:blue')]
fig,axs=plt.subplots(1,2,figsize=(11,5),layout='constrained')
for ax,j in zip(axs,[2,3]):
    truth=row['exact_dt004'][j];ax.axhline(truth,color='black',lw=1,label='Exact ensemble, same detector')
    vals=np.array(row['refinement'])[:,j]
    ax.axhspan(vals.min(),vals.max(),color='gray',alpha=.35,label='Observed dt refinement range')
    for k,(name,s,color) in enumerate(series):
        point=s['estimate'][j];ci=np.array(s['ci95'],dtype=float)[:,j]
        if np.isfinite(ci).all():
            ax.vlines(k,*ci,color=color,lw=2);ax.plot(k,point,'o',color=color)
        else:ax.text(k,.7,'unresolved',ha='center',rotation=90,transform=ax.get_xaxis_transform(),color=color)
    ax.set_xticks(range(3),[s[0] for s in series],fontsize=9);ax.set_xlim(-.4,2.4);ax.grid(alpha=.2)
axs[0].set_ylabel('Joint terminal Wilson loop')
axs[1].set_ylabel('Finite-window inverse temperature β')
axs[0].legend(fontsize=8)
fig.suptitle('3×3 Z₂, matter history H₀=.2: actual open-path EPoQ versus TPQ\nNominal 95% studentized intervals; unequal budgets; no speedup claim')
fig.savefig(root/'epoq_tpq_comparison.png',dpi=180);fig.savefig(root/'epoq_tpq_comparison.pdf')
