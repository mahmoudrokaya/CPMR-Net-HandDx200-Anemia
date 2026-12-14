"""Read-only thermal audit; exports aggregate evidence, not images or participant IDs."""
import argparse, collections, hashlib, json, re, struct, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

def main():
 p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent); a=p.parse_args(); root=a.root.resolve(); out=root/'Revision_R2_Audit'/'T10_Evidence'; out.mkdir(parents=True,exist_ok=True)
 errors=[]; formats=collections.Counter(); comparisons=collections.Counter(); palettes=collections.Counter(); ranges=collections.Counter(); source=[]; docs=[]; candidates=[]; pairs=0; total=0
 def save(name,obj): (out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
 def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
 def rel(f): return str(f.relative_to(root))
 for cls in ('Anemia','Normal'):
  base=root/'Data'/cls; bmps=sorted((base/'Thermal').glob('*.bmp')); pngs={f.stem.lower():f for f in (base/'Thermal_PNG').glob('*.png')}; total+=len(bmps)
  for f in bmps:
   try:
    with f.open('rb') as h: hdr=h.read(54)
    if hdr[:2]!=b'BM': raise ValueError('Not BMP')
    dib=struct.unpack_from('<I',hdr,14)[0]; offset=struct.unpack_from('<I',hdr,10)[0]; bpp=struct.unpack_from('<H',hdr,28 if dib>=40 else 24)[0]; compression=struct.unpack_from('<I',hdr,30)[0] if dib>=40 else None
    with Image.open(f) as im:
     arr=np.asarray(im); rgb=np.asarray(im.convert('RGB')); pal=im.getpalette(); formats[str((cls,im.mode,im.size,dib,bpp,compression,offset,tuple(sorted(im.info))))]+=1
     if pal: palettes[hashlib.sha256(bytes(pal)).hexdigest()]+=1
     ranges[str((cls,str(arr.dtype),int(arr.min()),int(arr.max()),bool(np.array_equal(rgb[:,:,0],rgb[:,:,1]) and np.array_equal(rgb[:,:,1],rgb[:,:,2]))))]+=1
     g=pngs.get(f.stem.lower()+'_thermal_norm') or pngs.get(f.stem.lower());
     if g is None: comparisons[cls+' missing PNG']+=1; continue
     pairs+=1
     with Image.open(g) as pi:
      dst=np.asarray(pi); gray=np.asarray(pi.convert('L')); comparisons[str((cls,'PNG',pi.mode,pi.size,str(dst.dtype)))]+=1
      if gray.shape!=rgb.shape[:2]: comparisons[cls+' shape mismatch']+=1; continue
      tests={'Pillow_L':np.asarray(im.convert('L')),'R':rgb[:,:,0],'G':rgb[:,:,1],'B':rgb[:,:,2]}
      if arr.ndim==2: tests['native_scalar_or_index']=arr
      for key,v in tests.items():
       for norm in ('identity','minmax_round','minmax_floor'):
        x=v.astype(float); span=x.max()-x.min()
        if norm!='identity':
         x=(x-x.min())*255/span if span else np.zeros_like(x); x=np.rint(x) if norm.endswith('round') else np.floor(x)
        if np.array_equal(x,gray): comparisons[cls+' exact '+key+' '+norm]+=1
      if dst.ndim==3 and dst.shape==rgb.shape and np.array_equal(dst,rgb): comparisons[cls+' exact RGB']+=1
   except Exception as e: errors.append({'class':cls,'item':hashlib.sha256(f.name.encode()).hexdigest()[:12],'error':type(e).__name__})
 pattern=re.compile(r'thermal|radiometr|palette|colou?r.?bar|emissiv|temperature|acclim|ambient|white.balance|calibrat|imread|cvtColor|normalize|convert\(',re.I)
 prefixes=('stage1_','stage2_','stage3_','stage4_','stage5','stage10a_','stage10b_','stage10c_','stage10i2_')
 roots=[root/'Codes',root/'Data'/'CPMR-Net-HandDx200-Anemia_PublicationRepo'/'Codes']
 for folder in roots:
  for f in sorted(folder.glob('*.py')):
   if not f.name.lower().startswith(prefixes): continue
   try:
    lines=f.read_text(encoding='utf-8',errors='replace').splitlines(); ids={j for i,l in enumerate(lines) if pattern.search(l) for j in range(max(0,i-3),min(len(lines),i+4))}; source.append({'path':rel(f),'sha256':sha(f),'lines':[{'line':i+1,'text':re.sub(r'(?i)(token|password|api_key)\s*=.*',r'\1 = [REDACTED]',lines[i])} for i in sorted(ids)]})
   except Exception as e: errors.append({'source':f.name,'error':type(e).__name__})
 for folder in [root/'Data',root/'Outputs',root/'Codes']:
  if not folder.exists(): continue
  for f in folder.rglob('*'):
   if not f.is_file(): continue
   name=f.name.lower(); suffix=f.suffix.lower()
   if suffix in ('.pdf','.docx','.xlsx','.txt','.md','.json','.csv','.xml','.ini','.yaml','.yml','.raw','.tiff','.tif') and re.search(r'calibrat|palette|radiometr|acqui|protocol|thermal|metadata|readme|camera|temperature|color.?bar|colour.?bar',name):
    candidates.append({'filename':f.name,'bytes':f.stat().st_size,'extension':suffix})
   if suffix not in ('.md','.txt') or f.stat().st_size>500000 or not re.search(r'readme|protocol|acqui|thermal|camera|calibrat',name): continue
   try:
    lines=f.read_text(encoding='utf-8',errors='replace').splitlines(); hits=[{'line':i+1,'text':l[:1200]} for i,l in enumerate(lines) if pattern.search(l) and not re.search(r'\bP\d{3}\b|@|password|token|api.key',l,re.I)];
    if hits: docs.append({'path':rel(f),'sha256':sha(f),'lines':hits[:150]})
   except Exception as e: errors.append({'source':f.name,'error':type(e).__name__})
 save('00_summary.json',{'expected_bmp':792,'bmp_found':total,'matched_png':pairs,'source_files':len(source),'documentation_files':len(docs),'candidate_files':len(candidates),'errors':len(errors),'note':'Pixel equivalence does not establish temperature calibration. Multiple matching transforms may be indistinguishable.'})
 save('01_BMP_Formats.json',dict(formats)); save('02_Palette_and_Intensity.json',{'embedded_palette_hash_counts':dict(palettes),'ranges_and_equal_channels':dict(ranges)}); save('03_Conversion_Comparison.json',dict(comparisons)); save('04_Source_Evidence.json',source); save('05_Acquisition_Documentation.json',docs); save('06_Candidate_Document_Inventory.json',candidates); save('07_Errors.json',errors)
 z=out.parent/'T10_Evidence_Results.zip'
 with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zz:
  for f in sorted(out.glob('*.json')): zz.write(f,f.name)
 print(z)
if __name__=='__main__': main()
