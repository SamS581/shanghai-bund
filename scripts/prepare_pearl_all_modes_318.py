"""Private candidate overlay: one coherent model, exact mode-specific masks
and registered actual photo materials. Alternate-light source files are not
committed or distributed publicly. No default promotion until validation."""
import json,shutil
from pathlib import Path
import numpy as np
base=Path('pearl-browser-317/narrow');source=Path('alternate-pearl-316-private');out=Path('pearl-overlay-318-private');out.mkdir(exist_ok=True);fs=out/'Full-scene';fs.mkdir(exist_ok=True);m=json.load(open(base/'Full-scene/scene-manifest.json'));L=m['pearlLandmark'];L['modes']=['dusk','day','night'];L['projectionByVariant']={'dusk':L['projection']};L['colorFiles']={}
colors=json.load(open(source/'mode-colors-report.json'));rows=json.load(open(source/'localized-source-manifest.json'));O=m['splat']['sceneOriginM']
for key in ['dayOvercast','dayClear','nightCyan']:
 L['projectionByVariant'][key]={'origin':O,'maxDepthM':1600,'sources':rows[key],'limits':'Actual training photo color, tower-local similarity fit. No full-scene registration correction.'};L['colorFiles'][key]=colors[key]['colorFile'];shutil.copyfile(source/colors[key]['colorFile'],fs/colors[key]['colorFile'])
 for q in rows[key]:
  for k in ['colorFile','depthFile']:shutil.copyfile(source/q[k],fs/q[k])
t=next(t for t in m['splat']['tiles'] if t['id']=='shared-far');t['pearlModeMasks']={};counts={}
for mode in ['day','night']:
 file=m['lightingVariants'][mode]['farFile']
 with open(base/'Full-scene'/file,'rb') as f:
  h=[]
  while True:
   s=f.readline().decode().strip();h.append(s)
   if s=='end_header':break
  n=int(next(s.split()[-1] for s in h if s.startswith('element vertex ')));cols=[s for s in h if s.startswith('property ')];A=np.fromfile(f,'<f4').reshape(n,len(cols))
 P=A[:,:3]+np.array(t['originM']);r=np.hypot(P[:,0]-L['axisXZ'][0],P[:,2]-L['axisXZ'][1]);bad=(P[:,1]>=L['lowY'])&(r<np.where(P[:,1]>=L['highY'],L['highRadius'],L['lowRadius']))
 mask=f'pearl-far-{mode}-318-keep.bin';(fs/mask).write_bytes((~bad).astype('u1').tobytes());t['pearlModeMasks'][mode]={'sourceFile':file,'file':mask,'kept':int((~bad).sum())};counts[mode]={'original':n,'removed':int(bad.sum()),'kept':int((~bad).sum())}
# Dusk assets from prior candidate, exact same shape, mask & projections.
for name in [L['file'],t['pearlDuskKeepMask']]+[r[k] for r in L['projection']['sources'] for k in ['colorFile','depthFile']]:shutil.copyfile(base/'Full-scene'/name,fs/name)
m['version']='0.318-candidate';(fs/'scene-manifest.json').write_text(json.dumps(m,separators=(',',':')))
report={'variants':{k:{'sources':len(v['sources']),'supportedPixels':sum(q['supportedPixels'] for q in v['sources'])} for k,v in L['projectionByVariant'].items()},'farMaskCounts':counts,'duskRemoved':273128-t['pearlDuskKeptPoints'],'limits':'Private experimental candidate. No alternate-light whole-photo validation yet. One geometry, registered actual photographic color, inferred unsupported fallback.'};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
