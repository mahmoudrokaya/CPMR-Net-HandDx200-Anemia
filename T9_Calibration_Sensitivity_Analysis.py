"""Read-only T9 audit. No model training. Python: pandas numpy scipy scikit-learn."""
from pathlib import Path
import argparse, zipfile, io, json, hashlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

def auc(y,s):
    return roc_auc_score(y,s) if len(set(y))==2 and np.isfinite(s).all() else np.nan

def fit(x,y):
    # L2 penalty on original score slope, C=1, intercept unpenalized.
    def obj(t):
        z=t[0]*x+t[1]; p=expit(z)
        return np.sum(np.logaddexp(0,z)-y*z)+.5*t[0]**2, np.array([np.dot(p-y,x)+t[0],sum(p-y)])
    r=minimize(obj,[0.,np.log(y.mean()/(1-y.mean()))],jac=True,bounds=[(0,None),(None,None)],method='L-BFGS-B')
    if not r.success: raise ValueError(r.message)
    return r.x

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent); a=ap.parse_args(); root=a.root; rev=root.parent/'Revision'/'New_Results'; out=root/'Revision_R2_Audit'/'T9_Evidence'; out.mkdir(parents=True,exist_ok=True)
    sources=[]; issues=[]; folds=[]; agg=[]; inventory=[]; matches=[]
    def read(p):
        sources.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}); return pd.read_csv(p,dtype={'participant_id':str})
    cp=rev/'CP03_Statistics'; run=cp/'Run_20261207_064128'; z=run.with_suffix('.zip')
    def canonical(name):
        p=run/name
        if p.exists(): return read(p)
        with zipfile.ZipFile(z) as f:
            names=[n for n in f.namelist() if Path(n).name.lower()==name.lower()]; assert len(names)==1,(name,names)
            b=f.read(names[0]); sources.append({'path':str(z)+'!'+names[0],'sha256':hashlib.sha256(b).hexdigest()}); return pd.read_csv(io.BytesIO(b),dtype={'participant_id':str})
    d=canonical('Canonical_predictions.csv'); orientation=canonical('Orientation_audit.csv'); orientation.to_csv(out/'01_Original_Orientation.csv',index=False)
    orientation.groupby(['model','setting'],dropna=False).agg(evaluations=('reversed','size'),reversals=('reversed',lambda x:sum(str(v).lower() in ('true','1','1.0') for v in x))).reset_index().to_csv(out/'02_Reversal_Counts.csv',index=False)
    base=rev/'CP01_Handcrafted'/'Run_20261206_032010'; v=read(base/'CP01_Validation_Predictions.csv'); t=pd.concat([read(base/'CP01_CV_Predictions.csv'),read(base/'CP01_Holdout_Predictions.csv')]); candidates=[]
    for key,g in t.groupby(['configuration','evaluation','repeat','fold'],dropna=False):
        h=v.copy()
        for col,val in zip(['configuration','evaluation','repeat','fold'],key): h=h[h[col].isna()] if pd.isna(val) else h[h[col]==val]
        candidates.append((str(key),g,h,'raw_score','true_label'))
    # Discover paired validation/test files for deep and frozen baselines; do not guess score orientation.
    for p in (root/'Outputs').rglob('*.csv'):
        if 'validation' not in p.name.lower() or 'prediction' not in p.name.lower(): continue
        for name in [p.name.replace('validation','test'),p.name.replace('validation','holdout')]:
            q=p.with_name(name)
            if not q.exists(): continue
            try:
                h=read(p); g=read(q)
                for score in ['raw_score','probability','logit','decision_score']:
                    if score in h and score in g and 'participant_id' in g and 'participant_id' in h:
                        label=next((c for c in ['label','true_label'] if c in h and c in g),None)
                        if label: candidates.append((str(q)+' | '+score,g,h,score,label))
            except Exception as e: issues.append(str(p)+': '+str(e))
    # Match candidates by exact test membership, labels and raw scores, never by AUC.
    for key,g in d.groupby(['model','setting','repeat','fold'],dropna=False):
        rec=dict(zip(['model','setting','repeat','fold'],key)); g=g.copy().sort_values('participant_id'); y=g.label.to_numpy(); x=g.raw_score.to_numpy(float); p=g.probability.to_numpy(float)
        if g.participant_id.duplicated().any() or not np.isfinite(x).all() or not np.isfinite(p).all(): issues.append(str(key)+': duplicate or invalid canonical rows'); continue
        g['raw_rank']=(rankdata(x)-.5)/len(x); g['constrained']=np.nan
        found=[]
        for name,tt,vv,score,label in candidates:
            if len(tt)!=len(g) or tt.participant_id.duplicated().any(): continue
            tt=tt.sort_values('participant_id')
            if not np.array_equal(tt.participant_id,g.participant_id) or not np.array_equal(tt[label],y): continue
            if not np.allclose(tt[score].to_numpy(float),x,rtol=1e-8,atol=1e-10): continue
            if len(vv)!=32 or vv.participant_id.duplicated().any() or set(vv.participant_id)&set(g.participant_id): continue
            vx=vv[score].to_numpy(float); vy=vv[label].to_numpy(int)
            if not np.isfinite(vx).all() or set(vy)!={0,1}: continue
            found.append((name,vv.sort_values('participant_id'),score,label))
        # Multiple equivalent copies allowed only if validation membership, labels and scores agree.
        if found:
            name,h,s,l=found[0]; equivalent=all(np.array_equal(h.participant_id,j.participant_id) and np.array_equal(h[l],j[k]) and np.allclose(h[s],j[c]) for _,j,c,k in found)
            if equivalent:
                try:
                    slope,intercept=fit(h[s].to_numpy(float),h[l].to_numpy(int)); g['constrained']=expit(slope*x+intercept); rec.update(slope=float(slope),intercept=float(intercept),validation_n=len(h),validation_positives=int(h[l].sum())); matches.append({**rec,'source':name,'equivalent_matches':len(found)})
                except Exception as e: issues.append(str(key)+': '+str(e))
            else: issues.append(str(key)+': ambiguous validation matches')
        else: issues.append(str(key)+': no exact validation match')
        rec.update(n=len(g),raw_auc=auc(y,x),original_auc=auc(y,p),constrained_auc=auc(y,g.constrained.to_numpy())); folds.append(rec); agg.append(g)
    pd.DataFrame(folds).to_csv(out/'03_Fold_Sensitivity.csv',index=False); pd.DataFrame(matches).to_csv(out/'04_Validation_Matches.csv',index=False)
    results=[]
    if agg:
        allg=pd.concat(agg)
        for (m,s),g in allg.groupby(['model','setting']):
            counts=g.groupby('participant_id').size(); expected=5 if str(s).lower() in ('cv','repeated_cv') or len(g)>198 else 1
            complete=len(counts)==(198 if expected==5 else 40) and counts.eq(expected).all() and g.groupby('participant_id').label.nunique().eq(1).all()
            row={'model':m,'setting':s,'participants':len(counts),'complete':bool(complete),'constrained_coverage':float(g.constrained.notna().mean())}
            for c in ['probability','raw_rank','raw_score','constrained']:
                if complete and g[c].notna().all():
                    a=g.groupby('participant_id').agg(label=('label','first'),score=(c,'mean')); row[c+'_auc']=auc(a.label.to_numpy(),a.score.to_numpy())
            results.append(row)
    pd.DataFrame(results).to_csv(out/'05_Participant_Aggregated_AUC.csv',index=False)
    (out/'06_Provenance.json').write_text(json.dumps(sources,indent=2)); (out/'07_Issues.json').write_text(json.dumps(issues,indent=2)); (out/'00_summary.json').write_text(json.dumps({'canonical_rows':len(d),'folds_processed':len(folds),'validation_matches':len(matches),'issues':len(issues),'method':'within-test-fold midrank percentiles, then participant mean; constrained logistic C=1 fitted on validation only; missing matches not imputed'},indent=2))
    with zipfile.ZipFile(out.parent/'T9_Evidence_Results.zip','w',zipfile.ZIP_DEFLATED) as f:
        for p in out.iterdir():
            if p.is_file(): f.write(p,p.name)
    print('Results:',out.parent/'T9_Evidence_Results.zip')
if __name__=='__main__': main()
