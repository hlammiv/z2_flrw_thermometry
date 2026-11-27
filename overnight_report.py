"""Report on the 5x5 campaign from whatever has finished (Markdown + JSON). Light: CPU, seconds to minutes.

Sections, each independent (a failure is written into the report, not raised):
  1. status: finished batches per run, queue logs;
  2. histories minus the function-based null at H = 0.1 and H = 0.05 (history_scaling.py,
     with the half-probe model error when both half models are sampled);
  3. paired rate comparison H = 0.05 minus H = 0.1 on the same TPQ vectors (same seed, vector 0),
     where the initial-state noise cancels;
  4. energy-matched Gibbs reference: each history's (and the null's) energy mapped to a Gibbs
     temperature T_E of the frozen H(a_end) by interpolating E(T), and the observables compared
     with the Gibbs values at T_E.
Run (from research/):
  python3 overnight_report.py --campaign RUNS/campaign_5x5_20261120 --out RUNS/campaign_5x5_20261120/REPORT.md
"""
import argparse,json,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np

KEY=['plaquette','electric','Wilson_2x2','Wilson_2x2_centred','Wilson_3x3','Y_center']
HIST=['dark_energy','matter','radiation']


def batches(d):return sorted(Path(d).glob('batch_????.npz'))


def load(dirs):
    recs=[{k:np.concatenate([np.load(f)[k] for f in batches(d)]) for k in np.load(batches(d)[0]).files} for d in dirs if batches(d)]
    return {k:np.concatenate([r[k] for r in recs]) for k in recs[0]} if recs else None


def null_names(C):
    f=next(Path(C,'null').glob('samples_s*/batch_*.npz'),None)
    return [str(x) for x in np.load(f)['names']] if f else None


def status(C):
    L=['| run set | directory | finished vectors |','|---|---|---|']
    for label,pat in [('histories H = 0.1','hist/s_*'),('histories H = 0.05','hist_H0.05/s_*'),('Gibbs reference','gibbs/s_*')]:
        for d in sorted(Path(C).glob(pat)):
            n=sum(len(np.load(f)['norm']) if 'norm' in np.load(f).files else len(next(v for k,v in np.load(f).items() if k.endswith('/norm'))) for f in batches(d))
            L.append(f'| {label} | `{d.relative_to(C)}` | {n} |')
    for m in ['null','null/half_a','null/half_b']:
        n=sum(len(np.load(f)['norm']) for f in Path(C,m).glob('samples_s*/batch_*.npz'))
        L.append(f'| null samples | `{m}` | {n} |')
    mom=[f for f in Path(C,'null').glob('moments_a*_s*.npz') if 'ckpt' not in f.name]
    L.append(f'| null moments | `null/moments_*` | {len(mom)} of 32 files |')
    tails=[]
    for q in ['gpu/queue.log','queue_stage2.log']:
        p=Path(C,q)
        if p.exists():tails+= [f'{q}: '+x[:160] for x in p.read_text().splitlines()[-4:]]
    return '\n'.join(L)+'\n\nLast queue lines:\n```\n'+'\n'.join(tails)+'\n```',None


def scaling(C,sub,label,research):
    dirs=[str(d) for d in sorted(Path(C).glob(f'{sub}/s_*')) if batches(d)]
    if not dirs:return f'No finished {label} vectors yet.',None
    out=Path(C,'analysis',f'history_scaling_{label}.json');out.parent.mkdir(exist_ok=True)
    cmd=[sys.executable,'history_scaling.py','--hist',*dirs,'--null',str(Path(C,'null')),'--out',str(out)]
    halves=[Path(C,'null',h) for h in ['half_a','half_b']]
    if all(any(h.glob('samples_s*/batch_*.npz')) for h in halves):cmd+=['--halves',*map(str,halves)]
    r=subprocess.run(cmd,cwd=research,capture_output=True,text=True)
    txt=f'`{" ".join(Path(c).name if "/" in c else c for c in cmd[1:3])} ...` (exit {r.returncode}); JSON: `{out.relative_to(C)}`\n```\n{r.stdout.strip()}\n{r.stderr.strip()[-1500:]}\n```'
    data=json.loads(out.read_text()) if r.returncode==0 and out.exists() else None
    if data and data.get('model_error'):
        names=data['observable_names'];me=data['model_error']
        txt+='\nModel (probe-noise) error from the two half models: '+', '.join(f'{k} {me[names.index(k)]:.4f}' for k in KEY if k in names)
    return txt,data


def paired_rate(C,names):
    pairs=[]
    for d in sorted(Path(C,'hist_H0.05').glob('s_*')):
        e=Path(C,'hist',d.name)
        if batches(d) and batches(e):pairs.append((np.load(batches(e)[0]),np.load(batches(d)[0]),d.name))
    if len(pairs)<2:return f'{len(pairs)} paired seeds so far; need 2.',None
    ix=[names.index(k) for k in KEY if k in names];res={}
    L=['| history | '+' | '.join(names[i] for i in ix)+' | ln P_down (stopped) |','|---'*(len(ix)+2)+'|']
    for h in HIST:
        dv=[];dl=[]
        for z1,z5,_ in pairs:
            n1,n5=z1['norm'][0],z5['norm'][0]
            dv.append(z5[f'{h}/obs'][0]/n5-z1[f'{h}/obs'][0]/n1)
            dl.append(np.log(z5[f'{h}/stopped'][0,1]/n5)-np.log(z1[f'{h}/stopped'][0,1]/n1))
        dv,dl=np.array(dv),np.array(dl);k=len(dv)
        m,s=dv.mean(0),dv.std(0,ddof=1)/np.sqrt(k);ml,sl=dl.mean(),dl.std(ddof=1)/np.sqrt(k)
        res[h]=dict(minus=m.tolist(),standard_error=s.tolist(),log_P_down=[ml,sl],seeds=[p[2] for p in pairs])
        L.append(f'| {h} | '+' | '.join(f'{m[i]:+.4f}({s[i]:.4f})' for i in ix)+f' | {ml:+.4f}({sl:.4f}) |')
    return f'{len(pairs)} seeds, vector 0 of each; mean and standard error over seeds of (H = 0.05) - (H = 0.1).\n\n'+'\n'.join(L),dict(names=names,results=res)


def hist_names(C):
    f=next(Path(C).glob('hist*/s_*/history_tpq.json'),None)
    return json.loads(f.read_text())['results'][HIST[0]]['observables']['names'] if f else None


def contrasts(C,names,gap=2.8):
    """No null needed: per history, absolute values and detector beta (ratio estimators over vectors,
    bootstrap), and history differences on the same initial vectors (paired)."""
    ix=[names.index(k) for k in KEY if k in names];L=[];out={}
    for sub in ['hist','hist_H0.05']:
        rec=load(sorted(Path(C).glob(f'{sub}/s_*')))
        if rec is None:continue
        n=len(rec['norm']);rng=np.random.default_rng(3);reps=[np.arange(n)]+[rng.integers(0,n,n) for _ in range(500)]
        def per(i,h):
            w=rec['norm'][i].sum();o=rec[f'{h}/obs'][i].sum(0)/w;row=[o]
            for pr in ['stopped','during']:
                up,dn=rec[f'{h}/{pr}'][i].sum(0) if f'{h}/{pr}' in rec else (np.nan,np.nan);row.append([np.log(dn/up)/gap])
            return np.concatenate(row)
        cfg=json.loads(next(Path(C).glob(f'{sub}/s_*/config.json')).read_text())['config']
        L+=[f'### `{sub}`: T0 = {cfg["temperature"]}, a_end = {cfg["a_end"]}, H(a_end) = {cfg["hubble"]}, {n} vectors\n',
            '| history | '+' | '.join(names[i] for i in ix)+' | beta_op stopped | beta_op during |','|---'*(len(ix)+3)+'|']
        vals={h:np.array([per(i,h) for i in reps]) for h in HIST}
        for h in HIST:
            v=vals[h];m,s=v[0],v[1:].std(0,ddof=1)
            L.append(f'| {h} | '+' | '.join(f'{m[i]:+.4f}({s[i]:.4f})' for i in ix)+f' | {m[-2]:.4f}({s[-2]:.4f}) | {m[-1]:.4f}({s[-1]:.4f}) |')
        L+=['','Paired differences (same vectors):','','| contrast | '+' | '.join(names[i] for i in ix)+' | beta_op stopped | beta_op during |','|---'*(len(ix)+3)+'|']
        out[sub]=dict(config=cfg,vectors=n,absolute={h:dict(estimate=vals[h][0].tolist(),standard_error=vals[h][1:].std(0,ddof=1).tolist()) for h in HIST})
        for a_,b_ in [('matter','dark_energy'),('radiation','dark_energy'),('radiation','matter')]:
            d=vals[a_]-vals[b_];m,s=d[0],d[1:].std(0,ddof=1)
            out[sub][f'{a_}-{b_}']=dict(estimate=m.tolist(),standard_error=s.tolist())
            L.append(f'| {a_} - {b_} | '+' | '.join(f'{m[i]:+.4f}({s[i]:.4f})' for i in ix)+f' | {m[-2]:+.4f}({s[-2]:.4f}) | {m[-1]:+.4f}({s[-1]:.4f}) |')
        L.append('')
    if not L:return 'No finished history vectors yet.',None
    out['names']=names+['beta_op_stopped','beta_op_during']
    return '\n'.join(L),out


def gibbs(C,names,sc01):
    dirs=[d for d in sorted(Path(C).glob('gibbs/s_*')) if batches(d)]
    if not dirs:return 'No Gibbs-reference vectors yet.',None
    rec=load(dirs);Ts=sorted({float(k.split('/')[0][1:]) for k in rec});n=len(rec[f'T{Ts[0]:g}/norm'])
    rng=np.random.default_rng(5);reps=[np.arange(n)]+[rng.integers(0,n,n) for _ in range(300)]
    def curves(i):
        E=[];O=[];B=[]
        for T in Ts:
            k=f'T{T:g}';w=rec[f'{k}/norm'][i].sum();E.append(rec[f'{k}/energy'][i].sum()/w);O.append(rec[f'{k}/obs'][i].sum(0)/w)
            up,dn=rec[f'{k}/stopped'][i].sum(0)/w;B.append(np.log(dn/up))
        return np.array(E),np.array(O),np.array(B)
    cur=[curves(i) for i in reps]
    ix=[names.index(k) for k in KEY if k in names]
    L=[f'{n} vectors, T = {Ts}. Each TPQ vector carries noise of order exp(-S/2) relative to its value; the bootstrap over few vectors underestimates it.\n','| T | energy | '+' | '.join(names[i] for i in ix)+' |','|---'*(len(ix)+2)+'|']
    E0,O0,_=cur[0]
    for j,T in enumerate(Ts):L.append(f'| {T:g} | {E0[j]:.3f} | '+' | '.join(f'{O0[j,i]:+.4f}' for i in ix)+' |')
    out=dict(temperatures=Ts,energy=E0.tolist(),obs=O0.tolist(),names=names)
    if sc01:
        r=sc01['results'];targets=[('null',r['null']['energy']['estimate'][0],np.array(r['null']['observables']['estimate']))]
        targets+=[(h,r[h]['energy']['estimate'][0],np.array(r[h]['minus_null']['estimate'])+np.array(r['null']['observables']['estimate'])) for h in HIST if h in r]
        L+=['','Energy-matched comparison at H = 0.1 (Gibbs error from a bootstrap over Gibbs vectors only; history and null errors are in the H = 0.1 table above):','',
            '| state | energy | T_E | '+' | '.join(f'{names[i]} - Gibbs' for i in ix)+' |','|---'*(len(ix)+3)+'|']
        out['matched']={}
        for lab,e,o in targets:
            vals=[]
            for E,O,_ in cur:
                s=np.argsort(E);T=np.interp(e,E[s],np.array(Ts)[s],left=np.nan,right=np.nan)
                g=np.array([np.interp(e,E[s],O[s,i]) for i in range(O.shape[1])]) if np.isfinite(T) else np.full(O.shape[1],np.nan)
                vals.append(np.r_[T,o-g])
            v=np.array(vals);m=v[0]
            with np.errstate(all='ignore'):
                import warnings;warnings.simplefilter('ignore');sd=np.nanstd(v[1:],0,ddof=1)
            out['matched'][lab]=dict(T_E=[m[0],sd[0]],minus_gibbs=m[1:].tolist(),gibbs_error=sd[1:].tolist())
            flag='' if np.isfinite(m[0]) else ' (outside the T grid)'
            L.append(f'| {lab} | {e:.3f} | {m[0]:.3f}({sd[0]:.3f}){flag} | '+' | '.join(f'{m[1+i]:+.4f}({sd[1+i]:.4f})' for i in ix)+' |')
    return '\n'.join(L),out


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--campaign',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    C=Path(a.campaign).resolve();research=Path(__file__).resolve().parent;names=null_names(C) or hist_names(C)
    md=[f'# 5x5 campaign report\n\nGenerated {time.ctime()} by `overnight_report.py` (regenerated after each stage; partial data are labelled by vector counts).\n']
    data={}
    def section(title,fn,*x):
        try:txt,d=fn(*x)
        except Exception:txt,d='Section failed:\n```\n'+traceback.format_exc()[-2000:]+'\n```',None
        md.append(f'## {title}\n\n{txt}\n');return d
    section('1. Status',status,C)
    sc01=section('2. Histories minus the null, H = 0.1',scaling,C,'hist','H0.1',research);data['H0.1']=sc01
    data['H0.05']=section('3. Histories minus the null, H = 0.05',scaling,C,'hist_H0.05','H0.05',research)
    if names:data['contrasts']=section('1b. Histories without a null: absolute values and paired history contrasts',contrasts,C,names)
    if names:
        data['paired_rate']=section('4. Paired rate comparison, H = 0.05 minus H = 0.1',paired_rate,C,names)
        data['gibbs']=section('5. Energy-matched Gibbs reference',gibbs,C,names,sc01)
    else:md.append('## 4-5. Paired rate and Gibbs comparisons\n\nWaiting for null samples (they supply the observable names).\n')
    Path(a.out).write_text('\n'.join(md))
    from large_thermal import clean
    Path(a.out).with_suffix('.json').write_text(json.dumps(clean({k:v for k,v in data.items() if k in ('paired_rate','gibbs','contrasts')}),indent=1))
    print('saved',a.out)


if __name__=='__main__':
    main()
