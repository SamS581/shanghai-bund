"""Select verified assets only; private standalone preview."""
import argparse,json,zipfile,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--near12',action='store_true');p.add_argument('--historic',choices=['off','atlas','clip'],default='off');p.add_argument('--water',action='store_true');p.add_argument('--overcast',action='store_true');p.add_argument('--day-field',type=Path);p.add_argument('--out',default='Bund-Integrated-250-Compact-Playable-Preview.zip');a=p.parse_args()
base=zipfile.ZipFile('Bund-Integrated-243-Private-Playable-Preview.zip');hi=zipfile.ZipFile('Bund-QA245-Overlay.zip');cl=zipfile.ZipFile('Bund-Historic-Clip-246-Candidate.zip');last=zipfile.ZipFile('Bund-QA248-SkyWater-Overlay.zip')
m=json.loads(last.read('Full-scene/scene-manifest.json'));maskRows={r['id']:r for r in json.load(open('near-historic-clip/report.json'))['rows']};files={f:base for f in base.namelist() if f.startswith('Full-scene/') or f=='Bund-quality-viewer.html'};files['Bund-quality-viewer.html']=Path('bund-progress/dist-quality/Bund-quality-viewer.html')
for f in hi.namelist():
 if f.startswith('Full-scene/') and not f.endswith('scene-manifest.json') and 'near-12-candidate' not in f:files[f]=hi
files['Full-scene/shared-far-v4-constrained.ply']=Path('shared-far-v4-constrained.ply')
files['Full-scene/overcast-sky-public-248.png']=last
for t in m['splat']['tiles']:
 if a.historic!='clip':t.pop('historicDuskFile',None);t.pop('historicDuskPoints',None)
 if t['id']=='near-12' and a.near12:
  t.update(file='near-12-candidate.ply',points=410898);files['Full-scene/near-12-candidate.ply']=hi
  # Existing historic-dusk variant predates this candidate. Do not silently
  # discard improved near12 tile on toggling historic unless revalidated.
  t.pop('historicDuskFile',None);t.pop('historicDuskPoints',None)
 if t.get('historicDuskFile'):
  q=maskRows[t['id']];t.pop('historicDuskFile');t['historicDuskMask']=q['maskFile'];f='Full-scene/'+q['maskFile'];files[f]=Path('near-historic-clip')/q['maskFile']
m['historicConsensus']['default']=a.historic!='off';m['environment']['nearWaterFit']['default']=a.water;m['environment']['overcastDaySky']['default']=a.overcast
if a.day_field:
 f=a.day_field.name;files['Full-scene/'+f]=a.day_field;m['lightingVariants']['day']['farFile']=f
m['version']='0.250';m['label']='Shanghai Bund full shoreline reconstruction preview'
# Remove unreferenced original dusk far file only when no legacy binding anywhere.
j=json.dumps(m);files={f:z for f,z in files.items() if f!='Full-scene/shared-far.ply' or 'shared-far.ply' in j}
refs=set()
def recurse(o):
 if isinstance(o,dict):
  for v in o.values():recurse(v)
 elif isinstance(o,list):
  for v in o:recurse(v)
 elif isinstance(o,str) and re.fullmatch(r'[\w.-]+\.(ply|webp|png|jpg|jpeg|bin|glb|wasm|js|ktx2|json)',o):refs.add(o)
recurse(m);missing=sorted(f for f in refs if 'Full-scene/'+f not in files);assert not missing,missing
with zipfile.ZipFile(a.out,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as out:
 for f,z in files.items():
  if f.endswith('scene-manifest.json'):continue
  out.writestr(f,z.read_bytes() if isinstance(z,Path) else z.read(f))
 out.writestr('Full-scene/scene-manifest.json',json.dumps(m))
 out.writestr('READ-ME.txt',base.read('READ-ME.txt'))
with zipfile.ZipFile(a.out) as z:assert z.testzip() is None;print('files',len(z.namelist()),'refs',len(refs),'bytes',Path(a.out).stat().st_size)
