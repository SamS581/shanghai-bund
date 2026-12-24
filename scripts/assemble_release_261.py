"""Build a selected integrated offline preview, keeping only referenced assets.
No raw owner media is packed; derived authorized textures stay in private release."""
import argparse,json,zipfile,re,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',default='Bund-Integrated-261-Playable-Preview.zip');p.add_argument('--version',default='0.261');p.add_argument('--longitudinal',action='store_true');p.add_argument('--bank',type=Path);p.add_argument('--bank-day-patch',type=Path);p.add_argument('--water-ripple',action='store_true');p.add_argument('--walkway',action='store_true');p.add_argument('--sky',action='store_true');p.add_argument('--density',action='store_true');p.add_argument('--night-long',choices=['off','tint','recolor'],default='off');p.add_argument('--day-long',choices=['off','tint','recolor'],default='off');p.add_argument('--granite',action='store_true');p.add_argument('--long-mesh',action='store_true');p.add_argument('--long-mesh-root',default='longitudinal-photo-263');p.add_argument('--day-east',action='store_true');a=p.parse_args()
base=zipfile.ZipFile('Bund-Integrated-250-Compact-Playable-Preview.zip');m=json.loads(base.read('Full-scene/scene-manifest.json'));files={f:base for f in base.namelist() if f.startswith('Full-scene/')};html=Path('bund-progress/dist-quality/Bund-quality-viewer.html')
def add(f,p):files['Full-scene/'+f]=Path(p)
if a.sky:
 name='overcast-sky-isotropic-256.png';add(name,'overcast-sky-256-isotropic/overcast-sky.png');m['environment']['overcastDaySky']['file']=name
if a.density:
 m['crowd']['densityBands']=json.load(open('crowd-density-254.json'))['bands'];m['crowd']['maxVisible']=64;m['crowd']['default']=False;m['crowd']['source']+=' Aggregate training-only pedestrian density; simulated figures remain optional and generic.'
if a.water_ripple:
 name='day-water-ripple.png';add(name,'day-water-ripple-258/day-water-ripple.png');m['lightingVariants']['day']['waterAppearance']={'textureFile':name,'scaleM':10,'strength':.34,'limits':'Owner-authorized high-frequency ripple residual from two training photos; movement is inferred.'}
if a.walkway:
 for q in json.load(open('walkway-clean-260/report.json'))['rows']:
  if not q['removed']:continue
  t=next(t for t in m['splat']['tiles'] if t['id']==q['id']);t['baseKeepMask']=q['baseKeepMask'];t['baseKeptPoints']=q['baseKeptPoints'];add(q['baseKeepMask'],Path('walkway-clean-260')/q['baseKeepMask'])
  if q.get('historicDuskMask'):
   t['historicDuskMask']=q['historicDuskMask'];t['historicDuskPoints']=q['historicDuskPoints'];add(q['historicDuskMask'],Path('walkway-clean-260')/q['historicDuskMask'])
if a.longitudinal:
 root=Path('longitudinal-native-252');r=json.load(open(root/'constrained/report.json'));O=json.load(open(root/'manifest.json'))['worldOriginM'];n='shared-longitudinal-dusk.ply';add(n,root/'constrained'/n)
 for mode,rule in [('dusk','original'),('day',a.day_long),('night',a.night_long)]:
  if rule=='off':continue
  t={'id':'shared-longitudinal-'+mode,'kind':'shared','originM':O,'file':n,'points':r['final'],'lightingModes':[mode],'quality':'Measured north/south architecture plus inferred lighting outside direct observations'}
  if rule=='recolor':
   name='longitudinal-'+mode+'-dc.bin';t.update(colorPatch=name,restColorScale=.35 if mode=='day' else .55);add(name,root/'relit'/name)
  elif rule=='tint':t['lightingTints']={mode:[.95,1.,1.04] if mode=='day' else [.53,.50,.50]}
  m['splat']['tiles'].append(t)
 if a.bank:
  n=a.bank.name;add(n,a.bank);head=a.bank.read_bytes()[:200].decode('ascii',errors='ignore');N=int(re.search(r'element vertex (\d+)',head).group(1));modes=['dusk']+(['day'] if a.day_long!='off' and not a.bank_day_patch else [])+(['night'] if a.night_long!='off' else [])
  m['splat']['tiles'].append({'id':'shared-longitudinal-bank','kind':'shared','originM':O,'file':n,'points':N,'lightingModes':modes,'lightingTints':{'day':[.93,.96,1.04],'night':[.53,.50,.50]},'quality':'Measured lower-bank field plus bounded inferred column completion'})
  if a.bank_day_patch:
   add(a.bank_day_patch.name,a.bank_day_patch);m['splat']['tiles'].append({'id':'shared-longitudinal-bank-day','kind':'shared','originM':O,'file':n,'points':N,'lightingModes':['day'],'colorPatch':a.bank_day_patch.name,'restColorScale':.35,'quality':'Observed alternate colors plus inferred fallback'})
if a.granite:
 name='measured-granite-grain.png';add(name,'measured-granite-261/'+name);m['coherentPavement'].update(grainFile=name,grainScaleM=.60,grainStrength=1.8)
if a.long_mesh:
 root=Path(a.long_mesh_root);m['longitudinalPhoto']=json.load(open(root/'manifest.json'))
 for layer in m['longitudinalPhoto']:
  for q in layer['sources']:
   for k in ['meshFile','colorFile','depthFile']:add(q[k],root/q[k])
if a.day_east:
 root=Path('east-day-264');m['dayEastPhotoSurfaces']=json.load(open(root/'manifest.json'))
 for q in m['dayEastPhotoSurfaces']['sources']:add(q['colorFile'],root/q['colorFile'])
m['version']=a.version;m['label']='Shanghai Bund shoreline reconstruction preview';refs=set()
def rec(o):
 if isinstance(o,dict):[rec(v) for v in o.values()]
 elif isinstance(o,list):[rec(v) for v in o]
 elif isinstance(o,str) and re.fullmatch(r'[\w.-]+\.(ply|webp|png|jpg|jpeg|bin|glb|wasm|js|ktx2|json)',o):refs.add('Full-scene/'+o)
rec(m);missing=refs-files.keys();assert not missing,missing
with zipfile.ZipFile(a.out,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 z.write(html,'Bund-quality-viewer.html')
 for f in sorted(refs):
  src=files[f];z.writestr(f,src.read_bytes() if isinstance(src,Path) else src.read(f))
 z.writestr('Full-scene/scene-manifest.json',json.dumps(m));z.writestr('READ-ME.txt',base.read('READ-ME.txt'))
with zipfile.ZipFile(a.out) as z:assert z.testzip() is None
print('files',len(refs),'bytes',Path(a.out).stat().st_size)
