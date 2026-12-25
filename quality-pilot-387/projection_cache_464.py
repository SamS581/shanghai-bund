"""Compact exact geometry/source-visibility cache for repeat cloud recovery.
Only encoded visibility, public source metadata, and gate alpha masks are
archived. No private original photography or private source pose manifests.
On restore public source RGB must reproduce exact prior bytes before gates
are rebuilt; don't silently substitute.
"""
import hashlib,json,sys,shutil
from pathlib import Path
import numpy as np
from PIL import Image
p=Path('quality-pilot-387');c=p/'projection-cache-464';c.mkdir(exist_ok=True)
banks=[('physical-sources-442-east','far-measurement-gate-442/manifest.json'),('physical-sources-406-west','measurement-gates-411/west-manifest.json')]
dirs=[a for a,b in banks]+['private-night-sources-453','private-day-sources-454','private-west-day-sources-457','north-city-sources-463']
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
if sys.argv[1]=='snapshot':
 records=[]
 for d,g in banks:
  orig=json.load(open(p/d/'manifest.json'))['sources'];target=json.load(open(p/g))['sources'];rr={r['key']:r for r in orig};gdir=c/d;gdir.mkdir(exist_ok=True)
  shutil.copyfile(p/d/'manifest.json',gdir/'public-source-manifest.json');shutil.copyfile(p/g,gdir/'public-gate-manifest.json')
  for r in target:
   src=rr[r['key']]['sourceFile'];dst=r['sourceFile']
   if src==dst:continue
   a=np.asarray(Image.open(src).convert('RGBA'));b=np.asarray(Image.open(dst).convert('RGBA'));assert a.shape==b.shape and np.array_equal(a[:,:,:3],b[:,:,:3])
   f=gdir/(r['key']+'-alpha.png');Image.fromarray(b[:,:,3]).save(f,compress_level=5);records.append({'dir':d,'key':r['key'],'sourceFile':src,'gatedFile':dst,'alphaFile':str(f.relative_to(c)),'rgbPixelSHA256':digest(a[:,:,:3]),'rgbaPixelSHA256':digest(b)})
 cache=[]
 for d in dirs:
  x=p/d
  if not (x/'encoded-visibility-report.json').exists():continue
  y=c/d;y.mkdir(exist_ok=True)
  files=[*x.glob('*-depth.png'),*x.glob('*-id.png'),*x.glob('*-building-tint.png'),*x.glob('*visibility-report.json')]
  for f in files:shutil.copyfile(f,y/f.name)
  cache.append({'dir':d,'files':[{ 'name':f.name,'sha256':hashlib.file_digest(open(f,'rb'),'sha256').hexdigest()} for f in files]})
 (c/'manifest.json').write_text(json.dumps({'gateRecords':records,'encodedDirectories':cache,'limits':'Geometry-derived 16-bit source depth/object visibility and exact public per-pixel gate masks. Private pose tables/images never archived here.'},indent=2));print('saved',len(records),'alpha gates',sum(len(q['files']) for q in cache),'visibility files')
elif sys.argv[1]=='restore':
 data=json.load(open(c/'manifest.json'));which=sys.argv[2:] or dirs
 for d in which:
  y=c/d;x=p/d
  if not y.exists():continue
  x.mkdir(exist_ok=True);rec=next(q for q in data['encodedDirectories'] if q['dir']==d)
  for r in rec['files']:
   f=y/r['name'];assert hashlib.file_digest(open(f,'rb'),'sha256').hexdigest()==r['sha256'];shutil.copyfile(f,x/f.name)
  if (y/'public-source-manifest.json').exists():
   shutil.copyfile(y/'public-source-manifest.json',x/'manifest.json')
   gate=dict(banks)[d];f=p/gate;f.parent.mkdir(exist_ok=True);shutil.copyfile(y/'public-gate-manifest.json',f)
   for r in data['gateRecords']:
    if r['dir']!=d:continue
    a=np.asarray(Image.open(r['sourceFile']).convert('RGBA')).copy();assert digest(a[:,:,:3])==r['rgbPixelSHA256'],r['key'];a[:,:,3]=np.asarray(Image.open(c/r['alphaFile']).convert('L'));assert digest(a)==r['rgbaPixelSHA256'];Image.fromarray(a).save(r['gatedFile'],compress_level=4)
  else:
   m=json.load(open(x/'manifest.json'))
   for s in m['sources']:
    s['visibilityTexture']=str(x/(s['key']+'-depth.png'));s['idTexture']=str(x/(s['key']+'-id.png'));assert Path(s['visibilityTexture']).exists() and Path(s['idTexture']).exists()
   (x/'manifest.json').write_text(json.dumps(m,indent=2))
  print('exact cache restored',d)
else:raise ValueError('snapshot or restore')
