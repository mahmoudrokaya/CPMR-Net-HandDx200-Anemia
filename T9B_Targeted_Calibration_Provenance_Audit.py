"""Read-only T9B. Requires numpy pandas scipy scikit-learn. No diagnostic training.
Exports aggregate evidence only; no participant identifiers or individual scores.
"""
from pathlib import Path
import argparse, hashlib, json, zipfile, io, re
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

def fit(x,y):
    def obj(t):
        z=t[0]*x+t[1]; e=expit(z)-y
        return np.sum(np.logaddexp(0,z)-y*z)+.5*t[0]**2, np.array([e@x+t[0],e.sum()])
    r=minimize(obj,[0.,logit(y.mean())],jac=True,bounds=[(0,None),(None,None)],method='L-BFGS-B')
    if not r.success: raise ValueError(str(r.message))
    return r.x

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent); root=ap.parse_args().root
    rev=root.parent/'Revision'/'New_Results'; out=root/'Revision_R2_Audit'/'T9B_Evidence'; out.mkdir(parents=True,exist_ok=True)
    issues=[]; sources={}; candidates=[]; rows=[]; matches=[]; aggregated=[]; inventory=[]
    def read(p):
        b=p.read_bytes(); sources[str(p)]=hashlib.sha256(b).hexdigest(); return pd.read_csv(io.BytesIO(b),dtype={'participant_id':str})
    run=rev/'CP03_Statistics'/'Run_20261207_064128'
    def canonical(n):
        if (run/n).exists(): return read(run/n)
        with zipfile.ZipFile(run.with_suffix('.zip')) as z:
            k=[k for k in z.namelist() if Path(k).name==n]; assert len(k)==1
            b=z.read(k[0]); sources[str(run.with_suffix('.zip'))+'!'+k[0]]=hashlib.sha256(b).hexdigest(); return pd.read_csv(io.BytesIO(b),dtype={'participant_id':str})
    d=canonical('Canonical_predictions.csv'); o=canonical('Orientation_audit.csv')
    mdir=root/'Outputs'/'Stage10I1_Participant_Level_Split_Strategy'/'tables'
    manifests={'cv':read(mdir/'repeated_stratified_5fold_train_val_test_splits.csv'),'holdout':read(mdir/'holdout_train_val_test_split.csv')}
    def normalized(df):
        df=df.copy(); df['participant_id']=df.participant_id.astype(str).str.strip(); return df.sort_values('participant_id')
    def add(p,q,g,h,score,label):
        if score in g and score in h and label in g and label in h and 'participant_id' in g and 'participant_id' in h:
            candidates.append((str(p),str(q),normalized(g),normalized(h),score,label))
    def group_pair(p,q,t,v,cols):
        for key,g in t.groupby(cols,dropna=False):
            key=key if isinstance(key,tuple) else (key,); h=v
            for c,k in zip(cols,key): h=h[h[c].isna()] if pd.isna(k) else h[h[c]==k]
            for s in ['raw_score','probability','decision_score','logit','saved_probability','replay_probability']:
                for l in ['label','true_label']:
                    add(p,q,g,h,s,l)
    base=rev/'CP01_Handcrafted'/'Run_20261206_032010'
    try:
        vp=base/'CP01_Validation_Predictions.csv'; v=read(vp)
        for name in ['CP01_CV_Predictions.csv','CP01_Holdout_Predictions.csv']:
            p=base/name; group_pair(p,vp,read(p),v,['configuration','evaluation','repeat','fold'])
    except Exception as e: issues.append('CP01: '+str(e))
    # Explicit historical CPMR holdout pair and repeated-CV pairs.
    op=root/'Outputs'; pairs=[(op/'Stage10N_Independent_Holdout_Test_Evaluation'/'predictions'/'independent_test_predictions.csv',op/'Stage10L_CPMRNet_Training_Engine'/'predictions'/'best_validation_predictions.csv')]
    dirs=[p for p in op.iterdir() if p.is_dir() and ('Stage10P_' in p.name or 'frozen' in p.name.lower() or 'resnet' in p.name.lower())]
    for folder in dirs:
        for p in folder.rglob('*.csv'):
            if 'validation' in p.name.lower() and 'prediction' in p.name.lower():
                for word in ['test','holdout']:
                    q=p.with_name(re.sub('validation',word,p.name,flags=re.I));
                    if q.exists(): pairs.append((q,p))
    for p,q in pairs:
        try:
            g,h=read(p),read(q)
            for s in ['raw_score','probability','decision_score','logit']:
                for l in ['label','true_label']: add(p,q,g,h,s,l)
        except Exception as e: issues.append(str(p)+' | '+str(q)+': '+str(e))
    # Discover archived frozen/reference and replay predictions, including combined split tables.
    for folder in [rev,op]:
        for p in folder.rglob('*.csv'):
            low=str(p).lower()
            if 'prediction' not in p.name.lower() or not any(k in low for k in ['frozen','resnet','cp02a','stage10p','baseline']): continue
            if '_section4' in low: continue
            try:
                t=read(p); inventory.append({'path':str(p),'columns':list(t.columns),'rows':len(t)})
                split=next((c for c in ['split','partition','subset'] if c in t),None)
                if split:
                    ss=t[split].astype(str).str.lower(); v=t[ss.isin(['val','validation'])]; g=t[ss.isin(['test','holdout','outer_test'])]
                    cols=[c for c in ['model','configuration','experiment','evaluation','repeat','fold','run','replicate','fraction'] if c in t]
                    if len(v) and len(g):
                        if cols: group_pair(p,p,g,v,cols)
                        else:
                            for s in ['raw_score','probability','decision_score','saved_probability','replay_probability']:
                                for l in ['label','true_label']: add(p,p,g,v,s,l)
            except Exception as e: issues.append(str(p)+': '+str(e))
    # Inventory coefficient tables and source snippets without exporting participant data.
    coeff=[]
    for folder in [rev,op]:
        for p in folder.rglob('*.csv'):
            if not any(k in p.name.lower() for k in ['calibrat','orientation','platt']): continue
            try:
                t=read(p); cs=[c for c in t if re.search('slope|intercept|coef|reversed',c,re.I)]; ids=[c for c in ['model','configuration','setting','evaluation','repeat','fold'] if c in t]
                if cs and 'participant_id' not in t: coeff.append({'path':str(p),'rows':t[ids+cs].to_dict('records')})
            except Exception as e: issues.append(str(p)+': '+str(e))
    for key,g in d.groupby(['model','setting','repeat','fold'],dropna=False):
        model,setting,r,f=key; rec=dict(model=model,setting=setting,repeat=r,fold=f); g=normalized(g); x=g.raw_score.to_numpy(float); p=g.probability.to_numpy(float); y=g.label.to_numpy(int)
        if g.participant_id.duplicated().any() or not np.isfinite(x).all() or not np.isfinite(p).all() or set(y)!={0,1}: issues.append(str(key)+': invalid canonical group'); continue
        ix=np.argsort(x); dx=np.diff(x[ix]); dp=np.diff(p[ix]); distinct=dx>0; tol=1e-12
        constant=np.ptp(p)<=tol; ties_ok=bool(np.all(np.abs(dp[~distinct])<=tol)); decreasing=bool(not constant and ties_ok and np.all(dp[distinct]<=tol) and np.any(dp[distinct]<-tol)); increasing=bool(not constant and ties_ok and np.all(dp[distinct]>=-tol) and np.any(dp[distinct]>tol))
        ra=roc_auc_score(y,x); pa=roc_auc_score(y,p); slope=resid=np.nan; ok=(p>0)&(p<1)
        if ok.sum()>=3 and np.ptp(x[ok])>0:
            slope,b=np.polyfit(x[ok],logit(p[ok]),1); resid=float(np.max(np.abs(logit(p[ok])-(slope*x[ok]+b))))
        oo=o[(o.model==model)&(o.setting==setting)]
        for c,k in [('repeat',r),('fold',f)]: oo=oo[oo[c].isna()] if pd.isna(k) else oo[oo[c]==k]
        flag=str(oo.iloc[0].reversed).lower() in ['true','1','1.0'] if len(oo)==1 else None
        rec.update(historical_flag=flag,raw_auc=ra,original_auc=pa,auc_complement_distinct=bool(abs(ra+pa-1)<1e-9 and abs(ra-pa)>1e-9),observed_decreasing=decreasing,observed_increasing=increasing,constant=bool(constant),descriptive_logit_slope=slope,logit_residual=resid,negative_descriptive_slope=bool(slope<0 and resid<1e-6))
        rows.append(rec); g['constrained']=np.nan
        mm=manifests['cv' if setting=='cv' else 'holdout']; mm=normalized(mm)
        if setting=='cv': mm=mm[(mm.repeat==r)&(mm.fold==f)]
        ss=mm.split.astype(str).str.lower(); mv=mm[ss.isin(['val','validation'])]; mt=mm[ss.isin(['test','holdout','outer_test'])]; tr=mm[ss=='train']
        def same(a,b,l): return len(a)==len(b) and not a.participant_id.duplicated().any() and np.array_equal(a.participant_id,b.participant_id) and np.array_equal(a[l].to_numpy(int),b.label.to_numpy(int))
        found=[]
        if len(mv)==32 and len(tr)>0 and not(set(mv.participant_id)&set(mt.participant_id) or set(mv.participant_id)&set(tr.participant_id) or set(mt.participant_id)&set(tr.participant_id)) and same(g,mt,'label'):
            for tp,vp,t,v,s,l in candidates:
                if same(t,g,l) and same(v,mv,l) and np.allclose(t[s].to_numpy(float),x,rtol=1e-8,atol=1e-10) and np.isfinite(v[s].to_numpy(float)).all(): found.append((tp,vp,v,s,l))
        status='missing_or_manifest_mismatch'
        if found:
            tp,vp,v,s,l=found[0]; vx=v[s].to_numpy(float); vy=v[l].to_numpy(int)
            if all(np.allclose(vx,h[c].to_numpy(float),rtol=1e-8,atol=1e-10) for _,_,h,c,_ in found) and set(vy)=={0,1}:
                try:
                    a,b=fit(vx,vy); g['constrained']=expit(a*x+b); status='matched'; matches.append({**{k:rec[k] for k in ['model','setting','repeat','fold']},'status':status,'test_source':tp,'validation_source':vp,'score_column':s,'label_column':l,'validation_n':len(v),'validation_positives':int(vy.sum()),'slope':a,'intercept':b,'constrained_auc':roc_auc_score(y,g.constrained),'equivalent_matches':len(found),'all_sources':json.dumps([(i,j,c) for i,j,_,c,_ in found])})
                except Exception as e: status='fit_failed'; issues.append(str(key)+': '+str(e))
            else: status='ambiguous'
        if status!='matched': matches.append({**{k:rec[k] for k in ['model','setting','repeat','fold']},'status':status,'equivalent_matches':len(found)})
        aggregated.append(g)
    a=pd.DataFrame(rows); a.to_csv(out/'01_Reversal_Reconciliation.csv',index=False); a.groupby(['model','setting'])[['historical_flag','observed_decreasing','auc_complement_distinct','constant','negative_descriptive_slope']].sum().reset_index().to_csv(out/'02_Reversal_Counts.csv',index=False)
    pd.DataFrame(matches).to_csv(out/'03_Validation_Provenance.csv',index=False)
    result=[]
    for (m,s),g in pd.concat(aggregated).groupby(['model','setting']):
        counts=g.groupby('participant_id').size(); complete=len(counts)==(198 if s=='cv' else 40) and counts.eq(5 if s=='cv' else 1).all() and g.groupby('participant_id').label.nunique().eq(1).all(); row=dict(model=m,setting=s,participants=len(counts),complete=bool(complete),coverage=float(g.constrained.notna().mean()))
        if complete and g.constrained.notna().all():
            h=g.groupby('participant_id').agg(label=('label','first'),score=('constrained','mean')); row['constrained_auc']=roc_auc_score(h.label,h.score)
        result.append(row)
    pd.DataFrame(result).to_csv(out/'04_Constrained_Aggregates.csv',index=False)
    for n,obj in [('05_Coefficient_Evidence',coeff),('06_Source_Inventory',inventory),('07_Provenance',sources),('08_Issues',issues),('00_summary',{'evaluations':len(rows),'matched':sum(m['status']=='matched' for m in matches),'issues':len(issues),'cv_counts':a[a.setting=='cv'][['historical_flag','observed_decreasing','auc_complement_distinct','constant','negative_descriptive_slope']].sum().to_dict()})]: (out/(n+'.json')).write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')
    with zipfile.ZipFile(out.parent/'T9B_Evidence_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.is_file(): z.write(p,p.name)
    print(out.parent/'T9B_Evidence_Results.zip')
if __name__=='__main__': main()
