"""Read-only targeted audit; no model execution or participant data export."""
import argparse,csv,json,re,hashlib,zipfile
from pathlib import Path
ROOT=r'E:\47\472\New_Papers\Anemia_Paper_International Journal of Imaging Systems and Technology_Major Revision\Experiments'
p=argparse.ArgumentParser();p.add_argument('--root',default=ROOT);a=p.parse_args();root=Path(a.root);src=root/'Outputs'
if not src.is_dir(): raise SystemExit(f'Missing {src}')
out=root/'Revision_R2_Audit'/'T6B_Evidence';out.mkdir(parents=True,exist_ok=True)
# Only aggregate result tables and metadata in development stages; no predictions or weights.
pattern=re.compile(r'^Stage10(?:L|R|S|T|U|V2?|W|X[A-Z]?|Y|Z)(?:_|$)',re.I)
secret=re.compile(r'participant_id|patient_id|subject_id|(^|_)name$|email|(^|_)label$|hemoglobin|^hb$|birth|address',re.I)
files=[];tables=[];summaries=[];errors=[];candidates=[]
for stage in sorted(src.iterdir()):
 if not stage.is_dir() or not pattern.match(stage.name): continue
 for f in sorted(stage.rglob('*')):
  if not f.is_file(): continue
  n=f.name.lower();rel=str(f.relative_to(root));parts=[x.lower() for x in f.relative_to(stage).parts]
  if any('prediction' in x or x in ('models','models_cv','checkpoints') for x in parts): continue
  if f.suffix.lower() not in ('.json','.csv'): continue
  if not re.search(r'summary|config|result|metric|experiment|comparison|ablation|history',n): continue
  if f.stat().st_size>5_000_000: continue
  try:
   raw=f.read_bytes();h=hashlib.sha256(raw).hexdigest();files.append(dict(path=rel,sha256=h,bytes=len(raw)))
   if f.suffix.lower()=='.json':
    obj=json.loads(raw.decode('utf-8-sig'))
    def clean(x):
     if isinstance(x,dict): return {k:clean(v) for k,v in x.items() if not secret.search(k)}
     if isinstance(x,list): return [clean(v) for v in x[:1000]]
     return x
    summaries.append(dict(path=rel,content=clean(obj)))
   else:
    with f.open(encoding='utf-8-sig',newline='') as stream:
     reader=csv.DictReader(stream);cols=reader.fieldnames or []
     if any(secret.search(c) and c.lower() not in ('model_name','classifier_name','backbone_name','experiment_name') for c in cols): continue
     rows=list(reader)
    if 'history' in n: 
     tables.append(dict(path=rel,columns=cols,row_count=len(rows),rows=[]));continue
    tables.append(dict(path=rel,columns=cols,row_count=len(rows),rows=rows[:1000],truncated=len(rows)>1000))
    if re.search(r'result|comparison|ablation',n) and not re.search(r'fold|holdout|pretraining_encoder',n):
     for i,row in enumerate(rows): candidates.append(dict(stage=stage.name,path=rel,row=i+2,evidence=row))
  except Exception as e: errors.append(dict(path=rel,error=str(e)))
for name,obj in [('01_file_inventory',files),('02_configuration_summaries',summaries),('03_aggregate_result_tables',tables),('04_candidate_configuration_rows',candidates),('05_errors',errors),('00_summary',dict(files=len(files),summaries=len(summaries),tables=len(tables),candidate_rows=len(candidates),errors=len(errors),configuration_count_final=False,scope='Archived Stage10 development outputs only; candidates require manual classification'))]:
 (out/(name+'.json')).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
z=root/'Revision_R2_Audit'/'T6B_Evidence_Results.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as arc:
 for f in sorted(out.glob('*.json')): arc.write(f,f.name)
print(z)
