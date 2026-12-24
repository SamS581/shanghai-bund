"""Small, independently extractable update for the verified v0.267 viewer.
All unchanged base resource bytes remain exact, no owner raw sources."""
import argparse,json,zipfile,hashlib,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--version',default='0.288');p.add_argument('--clean',choices=['none','narrow','wide'],default='narrow');p.add_argument('--day',choices=['prior','new'],default='prior');p.add_argument('--direct',action='store_true');p.add_argument('--foliage-bias',type=float);p.add_argument('--foliage-photo',action='store_true');p.add_argument('--out',default='Bund-288-Update-for-267.zip');a=p.parse_args()
base=zipfile.ZipFile('Bund-Integrated-267-Playable-Preview.zip');m=json.loads(base.read('Full-scene/scene-manifest.json'));new={}
def add(name,path):new['Full-scene/'+name]=Path(path)
m['version']=a.version;m['label']='Shanghai Bund shoreline reconstruction preview';m['eastPhotoSurfaces']['photoDepthBias']=.085;m['dayEastPhotoSurfaces']['photoDepthBias']=.085
root=Path('endpoint-pavement-271');atlas=json.load(open(root/'report.json'))['rows'];m['routeContext']={'source':'OSM ODbL 1.0, actual training-pixel consensus in texture; inferred nonwalkable background only','atlas':atlas}
for q in atlas:add(q['file'],root/q['file'])
if a.clean!='none':
 root=Path('east-walkway-clean-278' if a.clean=='wide' else 'east-walkway-clean-276')
 for q in json.load(open(root/'report.json'))['rows']:
  if not q['removed']:continue
  t=next(t for t in m['splat']['tiles'] if t['id']==q['id']);t['baseKeepMask']=q['baseKeepMask'];t['baseKeptPoints']=q['baseKeptPoints'];add(q['baseKeepMask'],root/q['baseKeepMask'])
  if q.get('historicDuskMask'):t['historicDuskMask']=q['historicDuskMask'];t['historicDuskPoints']=q['historicDuskPoints'];add(q['historicDuskMask'],root/q['historicDuskMask'])
if a.day=='new':
 root=Path('east-day-277-private');m['dayEastPhotoSurfaces']=json.load(open(root/'manifest.json'))
 for q in m['dayEastPhotoSurfaces']['sources']:add(q['colorFile'],root/q['colorFile'])
if a.direct:
 root=Path('direct-day-279-private');m['directDayPhotoSurfaces']=json.load(open(root/'manifest.json'))
 for q in m['directDayPhotoSurfaces']['sources']:
  for key in ['meshFile','depthFile','colorFile']:add(q[key],root/q[key])
if a.foliage_photo:
 root=Path('foliage-photo-283');report=json.load(open(root/'report.json'));m['foliageBacking']={'file':report['file'],'textureFile':report['textureFile'],'default':True,'limits':report['limits']};add(report['file'],root/report['file']);add(report['textureFile'],root/report['textureFile'])
elif a.foliage_bias is not None:
 root=Path('foliage-backing-275');meta=json.load(open(root/'report.json'));m['foliageBacking']={'file':meta['file'],'default':True,'depthBias':a.foliage_bias,'limits':meta['limits']};add(meta['file'],root/meta['file'])
new['Bund-quality-viewer.html']=Path('bund-progress/dist-quality/Bund-quality-viewer.html')
refs=set()
def rec(v):
 if isinstance(v,dict):[rec(x) for x in v.values()]
 elif isinstance(v,list):[rec(x) for x in v]
 elif isinstance(v,str) and re.fullmatch(r'[\w.-]+\.(ply|webp|png|jpg|jpeg|bin|glb|wasm|js|ktx2|json)',v):refs.add('Full-scene/'+v)
rec(m);refs.add('Bund-quality-viewer.html');refs.add('Full-scene/scene-manifest.json')
missing=refs-set(base.namelist())-set(new)
assert not missing,missing
hashes={};manifest=json.dumps(m).encode()
for n in sorted(refs):
 if n=='Full-scene/scene-manifest.json':data=manifest
 elif n in new:data=new[n].read_bytes()
 else:data=base.read(n)
 hashes[n]=hashlib.sha256(data).hexdigest()
readme=(f"Shanghai Bund v{a.version} preview update\n\nRequires both parts of v0.267 already extracted into one folder.\nExtract this entire update into that folder and allow replacing Bund-quality-viewer.html and Full-scene/scene-manifest.json. Merge Full-scene; do not replace the folder itself.\nOpen the HTML and select Full-scene. Select Start walking; WASD moves; mouse looks; Esc returns to controls. Lighting chooses day, dusk or night. Walking is bounded near the captured path. The foliage texture is a multi-view color-supported estimate, not a surveyed tree scan.\nThis is a reconstruction preview, not a completed lifelike scene. Inferred portions and optional crowds remain.\nPersonal-source derived imagery is private, not for republication without permission. Other sources retain their applicable licenses.\n").encode()
with zipfile.ZipFile(a.out,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 for n,path in new.items():z.write(path,n)
 z.writestr('Full-scene/scene-manifest.json',manifest);z.writestr('README-UPDATE.txt',readme);z.writestr('exact-update-sha256.json',json.dumps(hashes))
with zipfile.ZipFile(a.out) as z:assert z.testzip() is None
print('version',a.version,'references',len(hashes),'new',len(new),'bytes',Path(a.out).stat().st_size)
