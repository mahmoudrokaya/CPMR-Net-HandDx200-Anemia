"""Read-only T6 audit. Python 3.10+, pandas, matplotlib. No model training."""
import argparse, json, hashlib, re, zipfile
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=r'E:\47\472\New_Papers\Anemia_Paper_International Journal of Imaging Systems and Technology_Major Revision\Experiments'

def run(root, out):
    out.mkdir(parents=True,exist_ok=True)
    base=root/'Outputs'; stage=base/'Stage10P_Repeated_CrossValidation_Training'/'tables'
    paths=[stage/'repeated_cv_fold_results.csv',stage/'repeated_cv_training_history.csv']
    f,h=map(pd.read_csv,paths)
    keys=['repeat','fold']; expected={(r,k) for r in range(1,6) for k in range(1,6)}
    assert len(f)==25 and set(map(tuple,f[keys].values))==expected, 'Invalid fold coverage'
    assert not h.duplicated(keys+['epoch']).any(), 'Duplicate history epochs'
    assert set(map(tuple,h[keys].values))==expected, 'Invalid history coverage'
    a=f[keys+['best_epoch','best_val_auc','val_roc_auc','test_roc_auc']].copy().sort_values(keys)
    for c in ['best_val_auc','val_roc_auc','test_roc_auc']:
        assert a[c].between(0,1).all(), f'Invalid {c}'
    a['difference']=a.val_roc_auc-a.test_roc_auc
    v=a.merge(h[keys+['epoch','val_roc_auc']].rename(columns={'epoch':'best_epoch','val_roc_auc':'history_auc'}),on=keys+['best_epoch'],how='left',validate='one_to_one')
    v=v.merge(h.groupby(keys).val_roc_auc.max().rename('history_max').reset_index(),on=keys,validate='one_to_one')
    v['verified']=((v.history_auc-v.best_val_auc).abs()<1e-9)&((v.history_max-v.best_val_auc).abs()<1e-9)&((v.val_roc_auc-v.best_val_auc).abs()<1e-9)
    a.to_csv(out/'01_Paired_Validation_Test_AUC.csv',index=False)
    stats=a[['val_roc_auc','test_roc_auc','difference']].agg(['count','mean','std','median','min','max'])
    stats.to_csv(out/'02_Validation_Test_Summary.csv');v.to_csv(out/'03_Training_History_Verification.csv',index=False)
    rows=[]; candidates=[]; errors=[]
    for p in sorted(base.glob('Stage10*/**/*.json')):
        if not any(s in p.name.lower() for s in ('summary','config')): continue
        try:
            d=json.loads(p.read_text(encoding='utf-8-sig'))
            if not isinstance(d,dict): continue
            candidates.append({'path':str(p.relative_to(root)),'stage':p.relative_to(base).parts[0],'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'keys':';'.join(d.keys())})
            if 'best_model_file' in d and 'best_val_roc_auc' in d: records=[d]
            elif isinstance(d.get('results'),list): records=[r for r in d['results'] if isinstance(r,dict) and 'best_val_roc_auc' in r and 'best_model_file' in r]
            else: records=[]
            for r in records:
                rows.append({'stage':p.relative_to(base).parts[0],'configuration':r.get('baseline_name',d.get('title',p.stem)),'validation_auc':r['best_val_roc_auc'],'parameters':r.get('total_parameters'),'best_epoch':r.get('best_epoch'),'checkpoint':r['best_model_file'],'source':str(p.relative_to(root))})
        except Exception as e: errors.append({'path':str(p),'error':str(e)})
    pd.DataFrame(candidates).to_csv(out/'04_Development_Configuration_Inventory.csv',index=False)
    rr=pd.DataFrame(rows);rr.to_csv(out/'05_Configuration_Traceability.csv',index=False)
    # Broader candidate inventory: includes unsuccessful, classical probes and alternate runs; not a count of configurations.
    files=[]
    for p in sorted(base.glob('Stage10*/**/*')):
        if p.is_file() and p.suffix.lower() in ('.csv','.json','.pt','.pth') and re.search(r'config|summary|result|history|metric|best|comparison',p.name,re.I):
            files.append({'path':str(p.relative_to(root)),'bytes':p.stat().st_size})
    pd.DataFrame(files).to_csv(out/'09_Additional_Configuration_Candidates.csv',index=False)
    plt.rcParams.update({'font.size':15,'font.weight':'normal','axes.labelweight':'normal','svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(12,7));x=range(1,26)
    for i,(_,r) in enumerate(a.iterrows(),1): ax.plot([i,i],[r.val_roc_auc,r.test_roc_auc],color='0.72',lw=1.4,zorder=1)
    ax.scatter(x,a.val_roc_auc,label='Selected-checkpoint validation',s=65,zorder=3)
    ax.scatter(x,a.test_roc_auc,label='Outer test',marker='s',s=55,zorder=3)
    ax.axhline(.5,ls='--',color='0.5',lw=1);ax.set_xticks(list(x));ax.set_xlabel('Repeat–fold configuration');ax.set_ylabel('ROC-AUC');ax.set_ylim(.35,.95)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.13),ncol=2,frameon=False);ax.grid(axis='y',alpha=.2);fig.tight_layout()
    for ext in ['png','svg']: fig.savefig(out/f'06_Paired_Validation_Test_AUC.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)
    summary={'verified_runs':int(v.verified.sum()),'history_rows':len(h),'validation_higher':int((a.difference>0).sum()),'test_higher':int((a.difference<0).sum()),'ties':int((a.difference==0).sum()),'statistics':stats.to_dict(),'checkpoint_configuration_records':len(rows),'configuration_count_final':False,'errors':errors,'source_hashes':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (out/'07_Audit_Summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (out/'08_Audit_Report.md').write_text('# T6 audit\n\n'+f'Verified runs: {summary["verified_runs"]}/25.\n\n'+stats.to_string()+'\n\nConfiguration records are candidates, not an exhaustive count of all attempted models. Repeated folds are dependent. No training performed.\n',encoding='utf-8')
    with zipfile.ZipFile(out.parent/'T6_Evidence_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file(): z.write(p,p.name)
    print(json.dumps(summary,indent=2)); print('ZIP:',out.parent/'T6_Evidence_Results.zip')
    if not v.verified.all(): raise SystemExit('Verification failed: inspect report')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(ROOT));p.add_argument('--out',type=Path);a=p.parse_args();run(a.root,a.out or a.root/'Revision_R2_Audit'/'T6_Evidence')
