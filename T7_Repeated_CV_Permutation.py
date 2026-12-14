"""Reproduce CP01 H03, then globally permute labels and regenerate Stage10I1 splits."""
import argparse, hashlib, importlib.util, io, json, os, sys, zipfile, time
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import pandas as pd
import scipy, sklearn
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def loadbase(p):
    spec=importlib.util.spec_from_file_location('cp01_original',p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def partitions(y):
    ids=np.array(sorted(y.index)); labels=y.loc[ids].to_numpy()
    for r in range(1,6):
        for f,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42+r-1).split(ids,labels),1):
            tr,va=train_test_split(ids[a],test_size=.2,stratify=labels[a],random_state=42+r-1+f)
            yield r,f,tr,va,ids[b]

def evaluate(i,X,y,c,basepath):
    base=loadbase(basepath); yp=y.copy()
    if i: yp.iloc[:]=np.random.default_rng(20261213+i).permutation(y.to_numpy())
    rows=[]; preds=[]
    for r,f,tr,va,te in partitions(yp):
        seed=c['seed']+100*r+f; yt=yp.loc[tr].to_numpy(); yv=yp.loc[va].to_numpy(); ye=yp.loc[te].to_numpy()
        # Feature selection is identical across parameter candidates within a given inner split.
        # Reuse only that split's selector/scaler, never across folds or permutations.
        vals=np.zeros(len(c['grids']['RBF']))
        for j,(a,b) in enumerate(StratifiedKFold(c['inner_folds'],shuffle=True,random_state=seed).split(tr,yt)):
            from sklearn.preprocessing import StandardScaler
            cols,_=base.select(X.loc[tr[a]],yt[a],c); sc=StandardScaler().fit(X.loc[tr[a],cols]); A=sc.transform(X.loc[tr[a],cols]); B=sc.transform(X.loc[tr[b],cols])
            for k,params in enumerate(c['grids']['RBF']):
                m=base.model('RBF',params,seed+j); m.fit(A,yt[a]); vals[k]+=roc_auc_score(yt[b],m.decision_function(B))
        k=int(np.argmax(vals)); ff,_=base.fit(X.loc[tr],yt,'RBF',c['grids']['RBF'][k],seed,c)
        sv=base.score(ff,X.loc[va]); st=base.score(ff,X.loc[te]); cal=LogisticRegression(C=1,max_iter=1000).fit(sv.reshape(-1,1),yv); pt=cal.predict_proba(st.reshape(-1,1))[:,1]
        rows.append(dict(permutation=i,repeat=r,fold=f,auc=roc_auc_score(ye,pt),raw_auc=roc_auc_score(ye,st),slope=float(cal.coef_[0,0]),parameter_index=k,inner_auc=float(vals[k]/c['inner_folds'])))
        preds.extend(zip(te,ye,pt,st,[r]*len(te),[f]*len(te)))
    p=pd.DataFrame(preds,columns=['participant_id','true_label','probability','raw_score','repeat','fold']); a=p.groupby('participant_id').agg(label=('true_label','first'),probability=('probability','mean'),n=('true_label','size'))
    require(len(a)==198 and a.n.eq(5).all(),'Incomplete participant coverage')
    return dict(permutation=i,seed=20261213+i if i else None,aggregated_auc=roc_auc_score(a.label,a.probability),mean_fold_auc=float(np.mean([r['auc'] for r in rows]))),rows,p if i==0 else None

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent); ap.add_argument('--permutations',type=int,default=200); ap.add_argument('--jobs',type=int,default=2); ap.add_argument('--check-only',action='store_true'); args=ap.parse_args(); require(args.permutations>=200,'At least 200 permutations required')
    root=args.root.resolve(); rev=root.parent/'Revision'; basepath=rev/'Code/CP01_Handcrafted_Evaluation.py'; cfgpath=rev/'Code/CP01_Config.json'; cp=rev/'New_Results/CP01_Handcrafted/Run_20261206_032010'; cp00=rev/'New_Results/CP00_Protocol/Run_20261206_031355.zip'; out=root/'Revision_R2_Audit/T7_Evidence'; out.mkdir(parents=True,exist_ok=True)
    def read(name):
        p=cp/name
        if p.exists(): return p.read_bytes()
        with zipfile.ZipFile(cp.with_suffix('.zip')) as z: return z.read(name)
    prev=json.loads(read('CP01_Summary.json')); c=json.loads(cfgpath.read_text()); require(prev['config']==c,'Config mismatch'); require(digest(basepath)=='9eb4d679c8e4a931abd5054d53f511e666c9eea3ad789b68946058151bd349aa','CP01 source hash mismatch')
    inputs=[root/c[k] for k in ['global_file','local_file']]; hashes={str(p):digest(p) for p in inputs+[cp00,cfgpath]}; require(all(h in prev['input_hashes'].values() for h in hashes.values()),'Historical input hash mismatch')
    g,l=[pd.read_csv(p).set_index('participant_id',verify_integrity=True) for p in inputs]; l=l.loc[g.index]; y=g.label.astype(int); require(len(y)==198 and y.sum()==65 and y.equals(l.label.astype(int)),'Cohort mismatch'); base=loadbase(basepath); X=pd.concat([g.drop(columns=list(base.META),errors='ignore').add_prefix('global:'),l.drop(columns=list(base.META),errors='ignore').add_prefix('local:')],axis=1).apply(pd.to_numeric,errors='raise'); require(all(n.split(':',1)[1].startswith(('rgb_','thermal_')) for n in X),'Unexpected feature columns')
    with zipfile.ZipFile(cp00) as z: cv=pd.read_csv(io.BytesIO(z.read('CP00_Common_CV_Partitions.csv')))
    for r,f,tr,va,te in partitions(y):
        d=cv[(cv.repeat==r)&(cv.fold==f)]
        for s,ids in [('train',tr),('val',va),('test',te)]: require(list(d.loc[d.split==s,'participant_id'])==list(ids),f'Historical partition/order mismatch {r}/{f}/{s}; stop before permutations')
    obs,folds,p=evaluate(0,X,y,c,basepath); old=pd.read_csv(io.BytesIO(read('CP01_CV_Predictions.csv'))); old=old[old.configuration=='H03']; m=p.merge(old,on=['participant_id','repeat','fold'],suffixes=('_new','_old'),validate='one_to_one'); require(len(m)==len(old)==990,'Prediction membership mismatch'); require(np.array_equal(m.true_label_new,m.true_label_old),'Label mismatch'); err=float(np.max(np.abs(m.probability_new-m.probability_old))); rawerr=float(np.max(np.abs(m.raw_score_new-m.raw_score_old))); require(max(err,rawerr)<=1e-6,f'Observed replay mismatch {err}, {rawerr}')
    meta=dict(input_hashes=hashes,source_hash=digest(basepath),script_hash=digest(Path(__file__)),config=c,permutations=args.permutations,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,observed=obs,replay_probability_max_error=err,replay_raw_max_error=rawerr,split_order_verified=True,scheme='global participant label permutation; regenerate stratified outer and validation splits; original seeds')
    (out/'00_provenance.json').write_text(json.dumps(meta,indent=2)); print('Observed replay verified',obs,flush=True)
    if args.check_only: return
    # Checkpoint each batch; resume only with identical provenance.
    checkpoint=out/'checkpoint.json'; results=[obs]; allfolds=folds
    if checkpoint.exists():
        q=json.loads(checkpoint.read_text()); require(q['meta']==meta,'Checkpoint provenance differs'); results=q['results']; allfolds=q['folds']
    for start in range(len(results),args.permutations+1,max(1,args.jobs)):
        batch=Parallel(n_jobs=args.jobs)(delayed(evaluate)(i,X,y,c,basepath) for i in range(start,min(start+max(1,args.jobs),args.permutations+1)))
        for a,b,_ in batch: results.append(a); allfolds.extend(b); print('Permutation',a['permutation'],a['aggregated_auc'],flush=True)
        tmp=checkpoint.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(meta=meta,results=results,folds=allfolds))); tmp.replace(checkpoint)
    df=pd.DataFrame(results); df.to_csv(out/'01_Permutation_Statistics.csv',index=False); pd.DataFrame(allfolds).to_csv(out/'02_Fold_Statistics.csv',index=False)
    summary={}
    for col in ['aggregated_auc','mean_fold_auc']:
        v=df.loc[df.permutation>0,col].to_numpy(); o=obs[col]; k=int(sum(v>=o-1e-12)); summary[col]=dict(observed=o,B=len(v),exceedances=k,p_upper=(k+1)/(len(v)+1),null_mean=float(v.mean()),null_sd=float(v.std(ddof=1)),null_quantiles=np.quantile(v,[.025,.5,.975]).tolist())
    (out/'03_Summary.json').write_text(json.dumps(summary,indent=2)); archive=out.parent/'T7_Evidence_Results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['00_provenance.json','01_Permutation_Statistics.csv','02_Fold_Statistics.csv','03_Summary.json']: z.write(out/name,name)
    print(json.dumps(summary,indent=2)); print(archive)
if __name__=='__main__': main()
