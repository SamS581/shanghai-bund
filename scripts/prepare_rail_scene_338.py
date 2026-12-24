"""Prepare opt-in measured rail geometry, two fitted stone piers and
public actual face textures. Selected scene v0.335 remains baseline."""
from pathlib import Path
import json,shutil,os
import numpy as np
base=Path('release335');out=Path('rail-browser-338');source=Path('rail-piers-337');data=json.load(open('rail-curve-335/curve.json'))
piers=json.load(open(source/'report.json'))['piers']
meta={'version':1,'rangeZ':[data['points'][0]['z'],data['points'][-1]['z']],'blendM':1.0,'heightM':data['heightM'],'curve':[[q['z'],q['x']] for q in data['points']],'piers':[{k:q[k] for k in ['id','frontCenterXZ','tangentAngleRad','widthM','heightM','depthM','mountWorldM','shadeAnchorZ']} for q in piers],'stoneFrontFile':'rail-pier-front-337.webp','stoneCurbFile':'rail-curb-stone-337.webp','curbHeightM':.25,'curbWidthM':.28,'wireCount':8,'postPitchM':1.05,'postLeanM':.23,'limits':'Measured top curve and two actual pier solids; photo-guided curb / rail cross-section and spacing, unobserved faces inferred. Smooth transition to prior unchanged geometry.'}
for name in ('baseline','candidate'):
 f=out/name/'Full-scene';f.mkdir(parents=True,exist_ok=True)
 for p in (base/'Full-scene').iterdir():
  if p.is_file() and not (f/p.name).exists():os.link(p,f/p.name)
 shutil.copyfile('bund-progress/dist-quality/Bund-quality-viewer.html',out/name/'Bund-quality-viewer.html')
 if name=='candidate':
  m=json.load(open(f/'scene-manifest.json'));m['version']='0.338-candidate';m['railDetail']=meta
  (f/'scene-manifest.json').unlink();(f/'scene-manifest.json').write_text(json.dumps(m,separators=(',',':')))
  for n in (meta['stoneFrontFile'],meta['stoneCurbFile']):shutil.copyfile(source/n,f/n)
 print(name,len(list(f.iterdir())))
(out/'fixture-profile.json').write_text(json.dumps(meta,indent=2))
