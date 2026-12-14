"""T8: fixed historical CV partitions, nested stratified training subsets, both models.
Requires trusted local T7 and Stage10P scripts. Never overwrites historical outputs.
"""
import argparse, json, hashlib, io, zipfile, types, ast, copy
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import T7_Repeated_CV_Permutation as t7

def req(ok,msg):
    if not ok: raise RuntimeError(msg)
def digest(p): return t7.digest(p)
def read_cp(cp,name):
    if (cp/name).exists(): return (cp/name).read_bytes()
    with zipfile.ZipFile(cp.with_suffix('.zip')) as z: return z.read(name)
def subsets(tr,y,seed):
    # 25% nested within 50%, stratified at both steps; floor sizes match original holdout.
    half,_=train_test_split(tr,train_size=len(tr)//2,stratify=y.loc[tr],random_state=seed)
    quarter,_=train_test_split(half,train_size=len(tr)//4,stratify=y.loc[half],random_state=seed+1)
    return {25:quarter,50:half}
def svm(base,X,y,c,tr,va,te,seed):
    yt=y.loc[tr].to_numpy(); vals=np.zeros(len(c['grids']['RBF']))
    for j,(a,b) in enumerate(StratifiedKFold(c['inner_folds'],shuffle=True,random_state=seed).split(tr,yt)):
        for k,params in enumerate(c['grids']['RBF']):
            ff,_=base.fit(X.loc[tr[a]],yt[a],'RBF',params,seed+j,c)
            vals[k]+=roc_auc_score(yt[b],base.score(ff,X.loc[tr[b]]))
    k=int(np.argmax(vals)); ff,_=base.fit(X.loc[tr],yt,'RBF',c['grids']['RBF'][k],seed,c)
    sv=base.score(ff,X.loc[va]); st=base.score(ff,X.loc[te]); cal=LogisticRegression(C=1,max_iter=1000).fit(sv.reshape(-1,1),y.loc[va]); return cal.predict_proba(st.reshape(-1,1))[:,1],st,dict(parameter_index=k,slope=float(cal.coef_[0,0]))
def load_stage(path,out):
    # Execute imports, function/class definitions only; historical top-level mkdir and paths excluded.
    tree=ast.parse(path.read_text(encoding='utf-8-sig')); tree.body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef))]
    m=types.ModuleType('t8_stage10p'); exec(compile(tree,str(path),'exec'),m.__dict__)
    m.MAX_EPOCHS_OVERRIDE=None; m.PATIENCE_OVERRIDE=None
    m.MODELS_OUT=out/'models'; m.PRED_OUT=out/'predictions'
    for p in [m.MODELS_OUT,m.PRED_OUT]: p.mkdir(parents=True,exist_ok=True)
    return m
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent); ap.add_argument('--model',choices=['rbf','cpmr','both'],default='both'); ap.add_argument('--check-only',action='store_true'); ap.add_argument('--pilot',action='store_true'); ap.add_argument('--allow-cpu',action='store_true'); a=ap.parse_args()
    root=a.root.resolve(); rev=root.parent/'Revision'; out=root/'Revision_R2_Audit'/('T8_Pilot' if a.pilot else 'T8_Evidence'); out.mkdir(parents=True,exist_ok=True)
    cp=rev/'New_Results/CP01_Handcrafted/Run_20261206_032010'; bp=rev/'Code/CP01_Handcrafted_Evaluation.py'; cf=rev/'Code/CP01_Config.json'; c=json.loads(cf.read_text()); base=t7.loadbase(bp)
    prev=json.loads(read_cp(cp,'CP01_Summary.json')); req(prev['config']==c,'CP01 config mismatch'); req(digest(bp)=='9eb4d679c8e4a931abd5054d53f511e666c9eea3ad789b68946058151bd349aa','CP01 source mismatch')
    inputs=[root/c[k] for k in ['global_file','local_file']]; req(all(digest(p) in prev['input_hashes'].values() for p in inputs+[cf]),'Input hash mismatch')
    g,l=[pd.read_csv(p).set_index('participant_id',verify_integrity=True) for p in inputs]; l=l.loc[g.index]; y=g.label.astype(int); req(len(y)==198 and y.sum()==65 and y.equals(l.label.astype(int)),'Cohort mismatch')
    X=pd.concat([g.drop(columns=list(base.META),errors='ignore').add_prefix('global:'),l.drop(columns=list(base.META),errors='ignore').add_prefix('local:')],axis=1).apply(pd.to_numeric,errors='raise'); req(all(n.split(':',1)[1].startswith(('rgb_','thermal_')) for n in X),'Unexpected features')
    cp00=rev/'New_Results/CP00_Protocol/Run_20261206_031355.zip'; req(digest(cp00) in prev['input_hashes'].values(),'Protocol hash mismatch')
    with zipfile.ZipFile(cp00) as z: cv=pd.read_csv(io.BytesIO(z.read('CP00_Common_CV_Partitions.csv')))
    parts=list(t7.partitions(y)); old=pd.read_csv(io.BytesIO(read_cp(cp,'CP01_CV_Predictions.csv'))); old=old[old.configuration=='H03']; req(len(old)==990,'Missing historical H03 predictions')
    for r,f,tr,va,te in parts:
        d=cv[(cv.repeat==r)&(cv.fold==f)]
        for s,ids in [('train',tr),('val',va),('test',te)]: req(list(d.loc[d.split==s,'participant_id'])==list(ids),'Partition order mismatch')
    meta=dict(script=digest(Path(__file__)),t7=digest(Path(t7.__file__)),cp01=digest(bp),config=digest(cf),protocol=digest(cp00),features=[digest(p) for p in inputs],pilot=a.pilot,realizations=3,fractions=[25,50,100])
    def baseline(model,r,f,te):
        if model=='rbf':
            d=old[(old.repeat==r)&(old.fold==f)].set_index('participant_id').loc[te]; req(np.array_equal(d.true_label,y.loc[te]),'Baseline label mismatch'); return d.probability.to_numpy(),d.raw_score.to_numpy()
        p=stageout/'predictions'/f'test_predictions_R{r}_F{f}.csv'; d=pd.read_csv(p).set_index('participant_id',verify_integrity=True); req(set(d.index)==set(te),'CNN baseline membership mismatch'); d=d.loc[te]; req(np.array_equal(d.label,y.loc[te]),'CNN baseline labels mismatch'); return d.probability.to_numpy(),d.probability.to_numpy()
    models=['rbf','cpmr'] if a.model=='both' else [a.model]
    if 'cpmr' in models:
        import torch
        stage=root/'Codes/Stage10P_Repeated_CrossValidation_Training.py'; stageout=root/'Outputs/Stage10P_Repeated_CrossValidation_Training'; configpath=root/'Outputs/Stage10I4_Training_Configuration_Experiment_Control/configs/CPMRNet_training_config_v1.json'; losspath=root/'Outputs/Stage10K_Loss_Functions_Class_Imbalance/configs/CPMRNet_loss_config_v1.json'; config=json.loads(configpath.read_text()); loss=json.loads(losspath.read_text())
        def relocate(p):
            s=str(p).replace('\\','/'); req('/Outputs/' in s,'Cannot relocate '+s); return root/'Outputs'/s.split('/Outputs/',1)[1]
        pm=pd.read_csv(relocate(config['paths']['participant_manifest'])); rm=pd.read_csv(relocate(config['paths']['representation_manifest'])); orig=pd.read_csv(relocate(config['paths']['repeated_splits'])); rm['path']=rm.path.map(lambda p:str(relocate(p))); req(rm.path.map(lambda p:Path(p).is_file()).all(),'Missing representation files'); req(pm.set_index('participant_id').label.astype(int).loc[y.index].equals(y),'CNN manifest labels mismatch')
        for r,f,tr,va,te in parts:
            d=orig[(orig.repeat==r)&(orig.fold==f)]
            for s,ids in [('train',tr),('val',va),('test',te)]: req(list(d.loc[d.split==s,'participant_id'])==list(ids),'CNN partition order mismatch')
        meta.update(stage=digest(stage),cnn_config=digest(configpath),cnn_loss=digest(losspath),manifest=digest(relocate(config['paths']['representation_manifest'])),participant_manifest=digest(relocate(config['paths']['participant_manifest'])),torch=torch.__version__)
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); req(a.check_only or a.allow_cpu or device.type=='cuda','CUDA unavailable; use --allow-cpu only if intended'); m=load_stage(stage,out/'cnn_scratch'); req(sum(p.numel() for p in m.CPMRNet(config).parameters())==730918,'CNN architecture mismatch')
    for model in models:
        ps=[]
        for r,f,tr,va,te in parts:
            p,_=baseline(model,r,f,te); ps.extend(zip(te,p))
        agg=pd.DataFrame(ps,columns=['id','p']).groupby('id').p.mean(); auc=roc_auc_score(y.loc[agg.index],agg); req(abs(auc-({'rbf':.6840,'cpmr':.5742}[model]))<.0001,'Baseline AUC mismatch'); print(model,'archived baseline',auc,flush=True)
    if a.check_only: print('T8 preflight passed'); return
    # One private checkpoint per job, with predictions retained locally for exact aggregation.
    for model in models:
        md=out/model; md.mkdir(exist_ok=True); mp=md/'provenance.json'; relevant={k:v for k,v in meta.items() if model=='cpmr' or k not in ['stage','cnn_config','cnn_loss','manifest','participant_manifest','torch']}
        if mp.exists(): req(json.loads(mp.read_text())==relevant,'Checkpoint provenance mismatch')
        else: mp.write_text(json.dumps(relevant,indent=2))
        for r,f,tr,va,te in (parts[:1] if a.pilot else parts):
            for rep in range(1,4):
                ss=20261213+10000*r+100*f+rep*2; sub=subsets(tr,y,ss)
                for frac in [25,50,100]:
                    if frac==100 and rep!=1: continue
                    tag=f'R{r}_F{f}_S{rep}_P{frac}'; dest=md/(tag+'.json');
                    if dest.exists(): continue
                    train=tr if frac==100 else sub[frac]; req(not(set(train)&(set(va)|set(te))) and set(train)<=set(tr),'Leakage'); seed=c['seed']+100*r+f; extra={}
                    if frac==100: p,raw=baseline(model,r,f,te)
                    elif model=='rbf': p,raw,extra=svm(base,X,y,c,train,va,te,seed)
                    else:
                        sp=orig[(orig.repeat==r)&(orig.fold==f)].copy(); sp=sp[(sp.split!='train')|sp.participant_id.isin(train)]; cfg=copy.deepcopy(config); lc=copy.deepcopy(loss); lc['positive_class_weight_for_bce']=float((y.loc[train]==0).sum()/(y.loc[train]==1).sum()); cfg['data']['num_workers']=0
                        # Separate scratch directory for every run, original Stage10P training function.
                        scratch=out/'cnn_scratch'/tag; m.MODELS_OUT=scratch/'models'; m.PRED_OUT=scratch/'predictions'; m.MODELS_OUT.mkdir(parents=True,exist_ok=True); m.PRED_OUT.mkdir(parents=True,exist_ok=True)
                        row,hist,_=m.train_one_fold(cfg,lc,pm,rm,sp,r,f,device); hist.to_csv(scratch/'history.csv',index=False); d=pd.read_csv(m.PRED_OUT/f'test_predictions_R{r}_F{f}.csv').set_index('participant_id',verify_integrity=True); req(set(d.index)==set(te),'CNN test membership mismatch'); d=d.loc[te]; req(np.array_equal(d.label,y.loc[te]),'CNN test label mismatch'); p=d.probability.to_numpy(); raw=p; extra=dict(best_epoch=int(row['best_epoch']),best_val_auc=float(row['best_val_auc']),positive_weight=lc['positive_class_weight_for_bce'])
                    req(np.isfinite(p).all() and np.isfinite(raw).all(),'Nonfinite predictions'); record=dict(model=model,repeat=r,fold=f,realization=rep,fraction=frac,train_n=len(train),train_positive=int(y.loc[train].sum()),subset_seed=ss,train_hash=hashlib.sha256('\n'.join(sorted(map(str,train))).encode()).hexdigest(),auc=roc_auc_score(y.loc[te],p),raw_auc=roc_auc_score(y.loc[te],raw),archived=frac==100,**extra,predictions=[dict(id=str(i),label=int(y.loc[i]),p=float(v),raw=float(w)) for i,v,w in zip(te,p,raw)])
                    tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(record)); tmp.replace(dest); print(model,tag,record['auc'],flush=True)
    folds=[]; preds=[]
    for model in ['rbf','cpmr']:
        for p in sorted((out/model).glob('R*_F*_S*_P*.json')):
            d=json.loads(p.read_text()); pp=d.pop('predictions'); folds.append(d); preds.extend([dict(**{k:d[k] for k in ['model','repeat','fold','realization','fraction']},**v) for v in pp])
    fdf=pd.DataFrame(folds); pdf=pd.DataFrame(preds); fdf.to_csv(out/'01_Fold_Results.csv',index=False); summaries=[]
    for (model,frac,rep),d in pdf.groupby(['model','fraction','realization']):
        fd=fdf[(fdf.model==model)&(fdf.fraction==frac)&(fdf.realization==rep)]; req(not d.duplicated(['repeat','fold','id']).any(),'Duplicate predictions'); ag=d.groupby('id').agg(label=('label','first'),p=('p','mean'),raw=('raw','mean'),n=('label','size')); complete=len(fd)==25 and len(ag)==198 and ag.n.eq(5).all(); summaries.append(dict(model=model,fraction=int(frac),realization=int(rep),folds=len(fd),complete=bool(complete),aggregated_auc=roc_auc_score(ag.label,ag.p) if complete else None,mean_fold_auc=float(fd.auc.mean()),sd_fold_auc=float(fd.auc.std()) if len(fd)>1 else None))
    sdf=pd.DataFrame(summaries); sdf.to_csv(out/'02_Realization_Summary.csv',index=False); final=sdf[sdf.complete].groupby(['model','fraction']).agg(realizations=('realization','size'),mean_aggregated_auc=('aggregated_auc','mean'),sd_aggregated_auc=('aggregated_auc','std'),mean_fold_auc=('mean_fold_auc','mean')).reset_index(); final.to_csv(out/'03_Learning_Curves.csv',index=False)
    (out/'00_Provenance.json').write_text(json.dumps({model:json.loads((out/model/'provenance.json').read_text()) for model in ['rbf','cpmr'] if (out/model/'provenance.json').exists()},indent=2)); archive=out.parent/(out.name+'_Results.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['00_Provenance.json','01_Fold_Results.csv','02_Realization_Summary.csv','03_Learning_Curves.csv']: z.write(out/name,name)
    print(archive)
if __name__=='__main__': main()
