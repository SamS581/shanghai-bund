"""Validate completed local radiance sources and exact training separation.
No holdout photography read. Public report contains aggregates only."""
from pathlib import Path
from PIL import Image
import numpy as np,json,hashlib
p=Path('quality-pilot-387/skyline-route-525');m=json.load(open(p/'manifest-private.json'));rows=m['sources'];roles={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};assert len({x['sourceId'] for x in rows})==len(rows)
files={};z=[];wat=[];city=[];support=[];lamps=0
for q in rows:
 k=q['sourceId'];assert roles[k]['role']=='train' and q['role']=='train';assert np.array_equal(q['C'],roles[k]['cameraLocalM']);z.append(q['C'][2]);wat.append(q['waterPixels']);city.append(q['cityPixels']);support.append(q['depthSupportPixels']);lamps+=q['nearLampMasks']
 for s in ('-city.webp','-water.webp','-confidence.png','-depth-private.npz'):
  f=p/(k+s);a=f.read_bytes();files[f.name]={'bytes':len(a),'sha256':hashlib.sha256(a).hexdigest()}
  if s.endswith(('.webp','.png')):
   im=Image.open(f);assert im.size==(2048,1024);im.load();assert im.mode==('RGBA' if s.endswith('.webp') else 'RGB')
  else:
   d=np.load(f);assert d['worldXQuarterM'].shape==(512,1024) and d['support'].shape==(512,1024);assert d['worldXQuarterM'].min()>=390*4 and d['worldXQuarterM'].max()<=1900*4
z=np.sort(z);report={'completedTrainingSources':len(rows),'expectedTrainingSources':sum(x['role']=='train' for x in roles.values()),'wholePhotoHoldoutsExcluded':sum(x['role']=='holdout' for x in roles.values()),'checkedFiles':len(files),'checkedBytes':sum(x['bytes'] for x in files.values()),'cameraCoverageM':float(z[-1]-z[0]),'largestPreparedCameraGapM':float(np.max(np.diff(z))) if len(z)>1 else None,'medianCameraGapM':float(np.median(np.diff(z))) if len(z)>1 else None,'cityNativePixelSum':int(sum(city)),'waterNativePixelSum':int(sum(wat)),'depthProxySupportedPixelSum':int(sum(support)),'confirmedLampMasks':lamps,'limits':'Training sources only; depth proxies include inferred completion, not independent measured surface mesh. Dusk only. Complete source coverage does not mean all-angle photorealism.'}
(p/'asset-hashes-private.json').write_text(json.dumps(files,indent=2));(p/'validation-public.json').write_text(json.dumps(report,indent=2));print(report)
