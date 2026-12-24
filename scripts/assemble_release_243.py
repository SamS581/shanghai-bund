"""Reassemble private offline deliverable using only verified overlays."""
from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import Path
import argparse,json,hashlib,re
p=argparse.ArgumentParser();p.add_argument('--far',choices=['baseline','raw','pruned'],default='baseline');p.add_argument('--lower',action='store_true');p.add_argument('--out',default='Bund-Integrated-243-Private-Playable-Preview.zip');a=p.parse_args()
root=Path('.')
base=ZipFile('Bund-Integrated-237-Private-Playable-Preview.zip')
near=ZipFile('Bund-Near08-09-Hedge-238-Candidate.zip')
photos=ZipFile('Bund-Owner-West-Day-241-Candidate.zip')
night=ZipFile('Bund-Real-Day-Night-242-Candidate.zip')
lower=ZipFile('Bund-Lower-Street-Wide-243-Candidate.zip')
files={f:base for f in base.namelist() if f.startswith('Full-scene/') or f=='Bund-quality-viewer.html'}
for f in ['near-08.ply','near-09.ply','hedge-face.webp','hedge-top.webp']:files['Full-scene/'+f]=near
for f in photos.namelist():
 if f.startswith('Full-scene/') and not f.endswith('scene-manifest.json'):files[f]=photos
files['Full-scene/historic-night-facet-atlas.webp']=night
files['Full-scene/lower-street-atlas-wide.webp']=lower
files['Bund-quality-viewer.html']=lower
m=json.loads(lower.read('Full-scene/scene-manifest.json'))
m['version']='0.243';m['label']='Shanghai Bund — full shoreline reconstruction preview (dusk, daylight and night studies)'
m['westBorder']['lowerStreetAtlas']['default']=a.lower
m['ownerWestDay']['default']=False;m['nightFacadeAtlas']['default']=False;m['historicTimeFacades']['default']=False
if a.far!='baseline':
 path='shared-far-v4-'+a.far+'.ply';z=ZipFile('Bund-Far-V4-243-Candidate.zip');files['Full-scene/'+path]=z
 for t in m['splat']['tiles']:
  if t['id']=='shared-far':t.update(file=path,points=327528 if a.far=='raw' else 312657,quality='native adaptive alpha-masked field; 7500 optimization steps')
 # Drop redundant dusk-only baseline asset only if no other manifest references.
 if 'shared-far.ply' not in json.dumps(m):files.pop('Full-scene/shared-far.ply',None)
for t in m['splat']['tiles']:assert 'Full-scene/'+t['file'] in files, t
# Check literal file references, avoiding text prose filename fragments.
refs=set()
def recurse(o):
 if isinstance(o,dict):
  for k,v in o.items():recurse(v)
 elif isinstance(o,list):
  for x in o:recurse(x)
 elif isinstance(o,str) and re.fullmatch(r'[\w.-]+\.(ply|webp|png|jpg|jpeg|bin|glb|wasm|js|ktx2|json)',o):refs.add(o)
recurse(m)
missing=[f for f in refs if 'Full-scene/'+f not in files]
assert not missing,missing
readme='''Shanghai Bund full shoreline reconstruction preview
Extract the entire ZIP. Open Bund-quality-viewer.html in Chrome or Edge, choose the Full-scene folder, then select a route station and walk with WASD. Use the lighting control for dusk (actual 2026 capture), daytime and nighttime studies. The latter two are partly inferred, not whole-survey captures. The localized real facade study toggles are optional.
This is still a work-in-progress reconstruction with incomplete foreground, trees, occluded geometry, water and sky artifacts; not a lifelike finished experience. Capture credits: Mapillary CC BY-SA 4.0; see scene manifest and project documentation for specific sources. Private preview contains owner-authorized derived photo surfaces; do not republish those without permission.
'''
with ZipFile(a.out,'w',ZIP_DEFLATED,compresslevel=2) as out:
 for f,z in files.items():
  if f=='Full-scene/scene-manifest.json':continue
  out.writestr(f,z.read(f))
 out.writestr('Full-scene/scene-manifest.json',json.dumps(m))
 out.writestr('READ-ME.txt',readme)
with ZipFile(a.out) as z:
 assert z.testzip() is None
 print(len(z.namelist()),'files',len(refs),'manifest file references',Path(a.out).stat().st_size)
