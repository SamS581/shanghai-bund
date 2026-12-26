"""Fixed source-only water boxes, avoiding boat, pole and pedestrians.
Screen 504x336 variants with common render settings. Compare RGB error
and chromatic reflection contrasts, plus entire frame. Reserve views 62/70
untouched until full validation.
"""
import numpy as np,json
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-water-reflection-1689';ref=O/'source65-east-photo-private.jpg'
rects=[(20,376,345,451),(435,376,590,447)]
# Predeclared visible bright green/gold tower reflections in actual photo,
# plus nearby cooler open water. Vertical strips avoid the source lamp.
reflectionRects={'green':(462,377,507,429),'gold':(562,376,590,433),'neutral':(20,378,145,430)}
def calc(p):
 im=Image.open(p).convert('RGB');W,H=im.size;a=gaussian_filter(np.asarray(im,np.float32)/255,(.85,.85,0));b=gaussian_filter(np.asarray(Image.open(ref).convert('RGB').resize((W,H),Image.Resampling.LANCZOS),np.float32)/255,(.85,.85,0))
 mask=np.zeros((H,W),bool)
 def slices(rect):x,y,X,Y=np.rint(np.array(rect)*[W/900,H/600,W/900,H/600]).astype(int);return slice(y,Y),slice(x,X)
 for rec in rects:mask[slices(rec)]=True
 patches={k:{'actual':b[slices(rec)].mean((0,1)).tolist(),'render':a[slices(rec)].mean((0,1)).tolist()}for k,rec in reflectionRects.items()}
 return {'waterMAE':float(np.abs(a[mask]-b[mask]).mean()),'wholeMAE':float(np.abs(a-b).mean()),'reflectionPatchRGB':patches,'waterPixelCount':int(mask.sum())}
rows=[]
for p in sorted(O.glob('source65-*-preview.png')):
 if 'oidn' in p.name:continue
 rows.append({'variant':p.stem.removeprefix('source65-').removesuffix('-preview'),**calc(p)})
base=next((q for q in rows if q['variant']=='baseline'),None)
if base:
 for q in rows:q['waterImprovementPct']=100*(base['waterMAE']-q['waterMAE'])/base['waterMAE']
r={'source65FitOnly':True,'rectangles900':[list(q)for q in rects],'reflectionRects900':reflectionRects,'rows':rows,'limits':'Actual same-resolution screening previews, manually fixed unobstructed water regions. No source pixel projection onto water. Color may improve while specular wave appearance remains wrong; select visually and validate fresh reserve camera views.'}
(O/'water-reflection-eval-public.json').write_text(json.dumps(r,indent=2));print([(q['variant'],q['waterMAE'],q.get('waterImprovementPct'),q['reflectionPatchRGB'])for q in rows])
