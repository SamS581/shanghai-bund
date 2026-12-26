"""Download only selected clothed public HSRD-100 mesh+diffuse ZIP
assets, CC BY 4.0. Diverse casual walking poses, phone, photography,
natural standing and conversational gestures. No rig photos, metadata
beyond asset paths/heights, no Shanghai person identity. LOD1/LOD2
paired evaluation for six close-view poses; reduce diffuse previews
while retaining original source checksums for reproducibility.
"""
from pathlib import Path
import json,urllib.request,concurrent.futures,zipfile,hashlib,io,os
from PIL import Image
p=Path('quality-pilot-387/assets/hsrd-1438');o=p/'mesh-1441';o.mkdir(exist_ok=True);base='https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main/';headers={'User-Agent':'Mozilla/5.0'}
def get(url):
 with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=180) as r:return r.read()
manifest={}
for line in get(base+'manifest/poses.jsonl').splitlines():
 q=json.loads(line);manifest[q['pose_id']]={'heightM':float(q['height'])/100,'lod1':q['files']['lod1'],'lod2':q['files']['lod2']}
# Individual scan pose choices based strictly on public rendered previews
# of clothing/activity. Ten existing anonymous scan subjects only.
poses={
 'HSR0015-Body-035':'walking','HSR0015-Body-049':'photographing','HSR0015-Body-023':'standing',
 'HSR0023-Body-029':'standing','HSR0023-Body-046':'phone',
 'HSR0027-Body-004':'walking','HSR0027-Body-029':'photographing',
 'HSR0028-Body-016':'gesture','HSR0028-Body-021':'phone','HSR0028-Body-055':'photographing','HSR0028-Body-058':'walking',
 'HSR0040-Body-004':'standing','HSR0040-Body-031':'photographing','HSR0040-Body-037':'walking',
 'HSR0042-Body-008':'phone','HSR0042-Body-010':'gesture',
 'HSR0081-Body-010':'photographing','HSR0081-Body-011':'phone','HSR0081-Body-020':'walking',
 'HSR0102-Body-022':'photographing','HSR0102-Body-043':'walking',
 'HSR0112-Body-062':'walking','HSR0112-Body-065':'drink','HSR0112-Body-036':'walking',
 'HSR0161-Body-007':'phone','HSR0161-Body-011':'photographing','HSR0161-Body-015':'standing'}
high={'HSR0027-Body-004','HSR0028-Body-055','HSR0040-Body-031','HSR0081-Body-010','HSR0112-Body-062','HSR0161-Body-011'}
def run(job):
 id,lod=job;url=base+manifest[id][lod];d=o/(id+'-'+lod.upper());d.mkdir(exist_ok=True);rp=d/'asset-public.json'
 if rp.exists() and (d/'mesh.obj').exists() and (d/'diffuse.jpg').exists():
  a=json.load(open(rp));return a
 f=d/'download.tmp'
 # stream to bounded temporary archive to avoid loading multiple ZIPs in memory
 with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=180) as r,f.open('wb') as a:
  while True:
   b=r.read(1024*1024)
   if not b:break
   a.write(b)
   if a.tell()>180_000_000:raise RuntimeError('Source archive exceeds bounded per-asset size')
 sha=hashlib.file_digest(f.open('rb'),'sha256').hexdigest();n=f.stat().st_size
 with zipfile.ZipFile(f) as z:
  infos=[q for q in z.infolist() if not q.is_dir() and '..' not in Path(q.filename).parts and not Path(q.filename).is_absolute()]
  objs=[q for q in infos if Path(q.filename).suffix.lower()=='.obj'];assert len(objs)>=1;ob=max(objs,key=lambda x:x.file_size)
  textures=[q for q in infos if Path(q.filename).suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff'] and ('diffuse' in q.filename.lower() or 'albedo' in q.filename.lower()) and 'normal' not in q.filename.lower()]
  if not textures:raise RuntimeError('No identified diffuse map')
  tex=max(textures,key=lambda x:x.file_size);assert ob.file_size<100_000_000 and tex.file_size<150_000_000
  (d/'mesh.obj').write_bytes(z.read(ob));im=Image.open(io.BytesIO(z.read(tex))).convert('RGB');original=list(im.size);im.thumbnail((4096,4096) if lod=='lod1' else (2048,2048),Image.Resampling.LANCZOS);im.save(d/'diffuse.jpg',quality=94,subsampling=0)
 r={'poseId':id,'activity':poses[id],'lod':lod,'sourceUrl':url,'heightM':manifest[id]['heightM'],'zipSHA256':sha,'zipBytes':n,'meshSHA256':hashlib.file_digest((d/'mesh.obj').open('rb'),'sha256').hexdigest(),'textureSHA256':hashlib.file_digest((d/'diffuse.jpg').open('rb'),'sha256').hexdigest(),'originalTextureResolution':original,'previewTextureResolution':list(im.size),'path':d.name,'license':'CC BY 4.0'}
 rp.write_text(json.dumps(r,indent=2));f.unlink();return r
jobs=[(id,'lod2') for id in poses]+[(id,'lod1') for id in sorted(high)];results=[];failed=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
 pending={ex.submit(run,j):j for j in jobs}
 for f in concurrent.futures.as_completed(pending):
  try:a=f.result();results.append(a);print(a['poseId'],a['lod'],a['zipBytes'],flush=True)
  except Exception as e:failed.append({'job':pending[f],'error':str(e)[:160]});print('ERROR',pending[f],str(e)[:160],flush=True)
rep={'sourcePage':'https://huggingface.co/datasets/digitalrealitylab/HSRD-100','license':'CC BY 4.0','credit':'3D scans by Digital Reality Lab (www.digitalrealitylab.com), adapted from HSRD-100.','newSelectedPoseIds':len(poses),'verifiedLOD2':sum(x['lod']=='lod2' for x in results),'verifiedLOD1':sum(x['lod']=='lod1' for x in results),'assets':sorted(results,key=lambda x:(x['poseId'],x['lod'])),'failed':failed,'limits':'Multiple poses of the same ten previously used subjects; no new identities. Clothed scan previews only; static poses and baked texture lighting remain approximations. Converted previews with source archive checksum and original URL.'};(p/'acquisition-1441-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k not in ('assets','failed')},flush=True)
