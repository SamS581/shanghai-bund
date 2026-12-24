"""Prepare source-attributed planar frontage candidate from the measured map
alignment. Visible real day/night photographs are inherited from the earlier
mapped scene. Their location and base height remain estimates."""
import json,shutil
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
src=Path('bund-progress/public/facades');out=Path('historic-daynight');out.mkdir(exist_ok=True)
data=json.load(open('historic-front-fit-wide.json'));route=json.load(open('release230/Full-scene/scene-manifest.json'));g=route['pavement'];prof=json.load(open('west-border-profile.json'));nodes=prof['nodes']
def ground(x,z):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for k in g.get('planeBands',[]):
  a,b,c=k['planeYXZ'];l,h=k['blendZ'];t=np.clip((z-l)/(h-l),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
rows=[]
for r in data['rows']:
 if r['stereoSupport']<1000 or r['distinctTrainingViews']<12:continue
 x,z=r['frontXZ'];d=float(np.interp(z,[n['zM'] for n in nodes],[n['smoothDropM'] for n in nodes]));b=ground(x,z)-d
 q=dict(r);q['baseY']=float(b);q['photoBaseHeightM']=.6
 # Keep source alpha and original file; real illuminated sources are not recolored.
 for k in ['photoDay','photoNight']:
  if q[k]:
   f=src/q[k]
   if not f.is_file():q[k]=None;continue
   dest='historic-'+f.name;shutil.copyfile(f,out/dest);q[k]=dest
 if q['photoDay'] or q['photoNight']:rows.append(q)
json.dump({'source':'OpenStreetMap ODbL footprints, andreymaznyak / Mapillary CC BY-SA 4.0 training stereo; previous individual licensed facade photographs with repo attribution','rows':rows,'default':False,'limits':'Estimated front planes and base elevation fitted from training stereo; existing modeled facade heights. Visible facade photographs only, unobserved side/roof geometry remains in previous 3D field. Day/night candidate only.'},open(out/'historic-facade-manifest.json','w'),indent=2)
print('facades',len(rows),'day',sum(bool(r['photoDay']) for r in rows),'night',sum(bool(r['photoNight']) for r in rows),'supports',sum(r['stereoSupport'] for r in rows))
