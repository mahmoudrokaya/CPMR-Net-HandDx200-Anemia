"""Read-only T10B audit. Inspect archived functions before running; executes only
selected historical functions, never the original module's top-level workflow.
No image arrays or participant filenames are exported.
"""
import argparse, ast, collections, csv, hashlib, json, re, struct, zipfile, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageFile
import PIL

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def ident(s): return hashlib.sha256(str(s).lower().encode()).hexdigest()[:20]
def masks(p):
    h=p.read_bytes()[:138]; dib=struct.unpack_from('<I',h,14)[0]; bpp=struct.unpack_from('<H',h,28)[0]; comp=struct.unpack_from('<I',h,30)[0]; off=struct.unpack_from('<I',h,10)[0]
    n=4 if dib>=56 or comp==6 else 3
    m=struct.unpack_from('<'+'I'*n,h,54) if comp in (3,6) and off>=54+4*n else ()
    return dict(dib=dib,bpp=bpp,compression=comp,offset=off,masks=[hex(x) for x in m],encoding='RGB565' if m[:3]==(0xf800,0x7e0,0x1f) else 'RGB555' if m[:3]==(0x7c00,0x3e0,0x1f) else 'other_or_unknown')
def metrics(a,b):
    if a is None: return {'status':'unavailable'}
    a=np.asarray(a); b=np.asarray(b)
    if a.shape!=b.shape: return {'status':'shape_mismatch','shape':list(a.shape)}
    d=a.astype(float)-b.astype(float); n=int(np.count_nonzero(d)); return dict(status='ok',exact=n==0,different_pixels=n,percent=100*n/d.size,mae=float(np.abs(d).mean()),max_abs=float(np.abs(d).max()),rmse=float(np.sqrt((d*d).mean())))
def load_functions(p,iio):
    source=p.read_text(encoding='utf-8-sig'); tree=ast.parse(source); nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('normalize_to_uint8','read_thermal')]
    if len(nodes)!=2: raise ValueError('Expected two historical functions')
    # Reject file mutation, arbitrary imports and dynamic execution in selected functions.
    for n in nodes:
        for x in ast.walk(n):
            if isinstance(x,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal)): raise ValueError('Unexpected statement in historical function')
            if isinstance(x,ast.Call):
                name=x.func.attr if isinstance(x.func,ast.Attribute) else x.func.id if isinstance(x.func,ast.Name) else ''
                if name in ('save','write','write_text','write_bytes','unlink','remove','rename','replace','mkdir','rmdir','system','exec','eval','compile','__import__','run','Popen'): raise ValueError('Unexpected call: '+name)
    env={'np':np,'Image':Image,'ImageFile':ImageFile,'iio':iio,'Path':Path}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),env)
    return env, [{'name':n.name,'start':n.lineno,'end':n.end_lineno,'source':ast.get_source_segment(source,n)} for n in nodes]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent); a=ap.parse_args(); root=a.root.resolve(); out=root/'Revision_R2_Audit'/'T10B_Evidence'; out.mkdir(parents=True,exist_ok=True)
    errors=[]; rows=[]; counts=collections.Counter(); formats=collections.Counter(); sources=[]; logs=[]; docs=[]
    def save(n,v): (out/n).write_text(json.dumps(v,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    try: import imageio.v3 as iio; import imageio
    except ImportError: iio=None; imageio=None
    try: import cv2
    except ImportError: cv2=None
    ImageFile.LOAD_TRUNCATED_IMAGES=True
    repo=root/'Data'/'CPMR-Net-HandDx200-Anemia_PublicationRepo'; env=None
    for p in (root/'Codes'/'Stage2_Thermal_BMP_Decoder.py',repo/'Codes'/'Stage2_Thermal_BMP_Decoder.py'):
        if not p.exists(): continue
        try:
            e,fn=load_functions(p,iio); sources.append({'path':str(p.relative_to(root)),'sha256':sha(p),'functions':fn});
            if env is None: env=e
        except Exception as ex: errors.append({'stage':'source','error':str(ex)})
    archives=collections.defaultdict(list)
    for base in (root/'Outputs',repo/'Outputs'):
        stage=base/'Stage2_Thermal_BMP_Decoder'
        for p in stage.rglob('*.png'):
            if 'converted_thermal_png' in p.parts: archives[p.stem.lower()].append(p)
        for p in stage.rglob('thermal_bmp_decoding_audit.csv'):
            try:
                with p.open(encoding='utf-8-sig',newline='') as f:
                    rr=csv.DictReader(f); data=list(rr); logs.append({'path':str(p.relative_to(root)),'sha256':sha(p),'columns':rr.fieldnames,'rows':len(data),'reader_counts':dict(collections.Counter(str(r.get('reader',r.get('decoder','unknown'))) for r in data))})
            except Exception as ex: errors.append({'stage':'log','error':type(ex).__name__})
    for cls in ('Anemia','Normal'):
        base=root/'Data'/cls; pngs=collections.defaultdict(list)
        for p in (base/'Thermal_PNG').rglob('*'):
            if p.suffix.lower()=='.png': pngs[p.stem.lower()].append(p)
        for p in sorted((base/'Thermal').rglob('*')):
            if p.suffix.lower()!='.bmp': continue
            counts['bmp']+=1; key=ident(cls+'/'+p.stem); row={'class':cls,'item':key}
            try:
                m=masks(p); formats[json.dumps(m,sort_keys=True)]+=1; row['bmp_sha256']=sha(p); row['format']=m
                candidates=pngs.get(p.stem.lower()+'_thermal_norm') or pngs.get(p.stem.lower()) or []
                if len(candidates)!=1: row['pair_status']='missing_or_ambiguous'; counts['pair_issue']+=1; rows.append(row); continue
                g=candidates[0]; row['png_sha256']=sha(g); counts['paired']+=1
                with Image.open(g) as im: target=np.array(im); row['png_mode']=im.mode
                with Image.open(p) as im: raw=np.array(im); rgb=np.array(im.convert('RGB'))
                row['red_identity']=metrics(rgb[:,:,0],target); counts['red_exact']+=int(row['red_identity'].get('exact',False))
                if env:
                    try:
                        arr,reader=env['read_thermal'](p); row['historical_reader']=str(reader) if arr is not None else 'failed'; row['historical']=metrics(env['normalize_to_uint8'](arr) if arr is not None else None,target)
                    except Exception as ex: row['historical']={'status':'error','error':type(ex).__name__}
                else: row['historical']={'status':'source_unavailable'}
                counts['historical_exact']+=int(row['historical'].get('exact',False)); counts['historical_evaluated']+=int(row['historical']['status']=='ok')
                if not row['red_identity'].get('exact') or not row['historical'].get('exact'):
                    row['alternatives']={}; variants={'Pillow':raw}
                    if iio is not None:
                        try: variants['ImageIO']=iio.imread(p)
                        except Exception as ex: row['alternatives']['ImageIO']={'status':'error','error':type(ex).__name__}
                    if cv2 is not None:
                        try:
                            v=cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
                            if v is not None: variants['OpenCV_RGB']=v[:,:,::-1] if v.ndim==3 and v.shape[2]==3 else v[:,:,[2,1,0,3]] if v.ndim==3 and v.shape[2]==4 else v
                        except Exception as ex: row['alternatives']['OpenCV']={'status':'error','error':type(ex).__name__}
                    for name,v in variants.items():
                        try: row['alternatives'][name]=metrics(env['normalize_to_uint8'](v) if env else None,target)
                        except Exception as ex: row['alternatives'][name]={'status':'error','error':type(ex).__name__}
                    row['archive_copies']=[]
                    for q in archives.get(g.stem.lower(),[])+([] if g.stem.lower()==p.stem.lower()+'_thermal_norm' else archives.get(p.stem.lower()+'_thermal_norm',[])):
                        with Image.open(q) as im: comparison=metrics(np.array(im),target)
                        row['archive_copies'].append({'location':'repository' if repo in q.parents else 'outputs','sha256':sha(q),'comparison':comparison})
            except Exception as ex: errors.append({'item':key,'error':type(ex).__name__}); row['error']=type(ex).__name__
            rows.append(row)
    for base in (root/'Data',root/'Outputs'):
        for p in base.rglob('*'):
            if p.is_file() and p.suffix.lower() in ('.pdf','.docx','.doc','.xlsx','.txt','.md','.json','.xml','.raw','.tiff','.tif') and re.search(r'camera|acqui|protocol|radiometr|emissiv|palette|color.?bar|colour.?bar|calibrat',p.name,re.I):
                docs.append({'file_id':ident(p.relative_to(root)),'extension':p.suffix,'category':re.findall(r'camera|acqui|protocol|radiometr|emissiv|palette|color.?bar|colour.?bar|calibrat',p.name,re.I),'bytes':p.stat().st_size})
    save('00_summary.json',{'counts':dict(counts),'expected':792,'errors':len(errors),'versions':{'python':sys.version,'numpy':np.__version__,'Pillow':PIL.__version__,'ImageIO':getattr(imageio,'__version__',None),'OpenCV':getattr(cv2,'__version__',None)},'source_available':env is not None,'note':'Exact reproduction does not establish radiometric validity.'}); save('01_BMP_Masks.json',[{'format':json.loads(k),'count':v} for k,v in formats.items()]); save('02_Historical_Functions.json',sources); save('03_Pair_Results.json',rows); save('04_Discrepancies.json',[r for r in rows if not r.get('red_identity',{}).get('exact') or not r.get('historical',{}).get('exact')]); save('05_Conversion_Logs.json',logs); save('06_Acquisition_Candidates.json',docs); save('07_Errors.json',errors)
    z=out.parent/'T10B_Evidence_Results.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
        for p in sorted(out.glob('*.json')): f.write(p,p.name)
    print(json.dumps(dict(counts),indent=2)); print(z)
if __name__=='__main__': main()
