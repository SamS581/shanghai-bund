"""Manual multi-view correspondence for the adjoining gray cloth-covered
gable and lower cornice visible to the right of corrected Jin Yan corner.
Fit source60,65,73; candidate-reserve62 marks not used. Individual roof
depth and hidden walls remain inferred from the observed outline."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-jinyan-adjoining-wing-1679';O.mkdir(exist_ok=True);S=J/'signal-west-native-facade-1674'
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];d=np.array([-25.,-2.,5.]);f=d/np.linalg.norm(d);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
obs={'gable_left_eave':{60:[175,65],62:[230,65],65:[351,61],73:[565,106]},'gable_ridge':{60:[241,55],62:[286,53],65:[416,49],73:[610,97]},'gable_right_eave':{60:[302,80],62:[354,79],65:[468,76],73:[644,117]},'lower_wing_roof_right':{60:[372,112],62:[424,112],65:[550,107],73:[695,140]}}
rows=[];points={}
for key,oi in obs.items():
 A=[];b=[]
 for i,uv in oi.items():
  if i==62:continue
  x,y=uv;ray=f+(x+.5-450)/600*r+(300-y-.5)/600*u;ray/=np.linalg.norm(ray);P=np.eye(3)-np.outer(ray,ray);A.append(P);b.append(P@C[i])
 p=np.linalg.lstsq(np.vstack(A),np.concatenate(b),rcond=None)[0];points[key]=p.tolist()
 for i,uv in oi.items():
  q=p-C[i];t=np.array([449.5+600*(q@r)/(q@f),299.5-600*(q@u)/(q@f)]);rows.append({'feature':key,'camera':i,'role':'candidate-reserve'if i==62 else 'fit','markedXY':uv,'projectedXY':t.tolist(),'pixelError':float(np.linalg.norm(t-uv))})
rpt={'triangulatedOutlineXYZ':points,'rows':rows,'fitCameras':[60,65,73],'candidateReserveCamera':62,'frontEaveWidthM':float(np.linalg.norm(np.array(points['gable_right_eave'])-np.array(points['gable_left_eave']))),'limits':'Corresponding front visible eaves, ridge and lower roof were manually marked. Reserve eaves agree subpixel-to-1px; ridge and lower right less certain; roof and side depth not surveyed. Provisional connected wing does not create an interior or new accessible area.'}
(O/'wing-outline-public.json').write_text(json.dumps(rpt,indent=2))
for i in(60,62,65,73):
 im=Image.open(S/f'source{i}-west-photo-private.jpg').convert('RGB');dr=ImageDraw.Draw(im)
 for q in rows:
  if q['camera']!=i:continue
  x,y=q['markedXY'];a,b=q['projectedXY'];dr.ellipse((x-4,y-4,x+4,y+4),outline=(255,220,48),width=2);dr.ellipse((a-4,b-4,a+4,b+4),outline=(25,245,130),width=2)
 im.save(O/f'source{i}-wing-outline-private.jpg',quality=93)
print(json.dumps(rpt,indent=2))
