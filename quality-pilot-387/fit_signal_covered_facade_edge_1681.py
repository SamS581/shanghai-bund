"""Fit vertical right edge of the gray construction-covered mapped building
from source65/73, explicitly verify in unused source70. Two points per
visible line (three in source65), fixed camera poses; solve intersection
of horizontal ray normals. Estimate upper edge height from source73 only;
source70 top is near frame edge, so height is not a full survey."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-covered-facade-edge-1681';O.mkdir(exist_ok=True);S=J/'signal-west-native-facade-1674'
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];d=np.array([-25.,-2.,5.]);f=d/np.linalg.norm(d);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
obs={65:[[154,5],[158,125],[165,303]],73:[[445,18],[445,70]],70:[[363,5],[365,85],[368,310]]}
A=[];b=[]
for i,ps in obs.items():
 if i==70:continue
 for x,y in ps:
  ray=f+(x+.5-450)/600*r+(300-y-.5)/600*u;w=ray[[0,2]];w/=np.linalg.norm(w);n=np.array([-w[1],w[0]]);A.append(n);b.append(n@C[i,[0,2]])
p=np.linalg.lstsq(np.array(A),np.array(b),rcond=None)[0];prior=np.array([160.163,579.27])
def proj(XZ,i,y):
 Q=np.array([XZ[0],0,XZ[1]])-C[i];k=(299.5-y)/600;h=(k*(Q@f)-(Q@u))/(u[1]-k*f[1]);Q[1]+=h;return 449.5+600*(Q@r)/(Q@f),h
height=proj(p,73,18)[1];rows=[]
for i,pp in obs.items():
 for x,y in pp:
  a,h=proj(prior,i,y);v,h2=proj(p,i,y);rows.append({'camera':i,'markedXY':[x,y],'role':'candidate-reserve'if i==70 else 'fit','previousProjectedX':float(a),'candidateProjectedX':float(v),'previousPixelError':abs(a-x),'candidatePixelError':abs(v-x)})
res=[q for q in rows if q['role']=='candidate-reserve'];rep={'mapWay':'1156865544','priorCornerXZ':prior.tolist(),'triangulatedCornerXZ':p.tolist(),'rigidHorizontalShiftXZ':(p-prior).tolist(),'oldTopY':39.0,'estimatedTopY':float(height),'fixedBaseY':-5.58,'rows':rows,'reserveMedianPixelErrorBefore':float(np.median([q['previousPixelError']for q in res])),'reserveMedianPixelErrorAfter':float(np.median([q['candidatePixelError']for q in res])),'limits':'Horizontal edge fit source65/73 and reserve70. Source62 is ambiguous (visible side corner), excluded. Top height estimated from visible upper edge in source73 only, not separately surveyed. Existing whole mesh is translated and scaled vertically; unseen footprint stays prior.'};(O/'covered-facade-edge-public.json').write_text(json.dumps(rep,indent=2));print(rep)
for i,ps in obs.items():
 im=Image.open(S/f'source{i}-west-photo-private.jpg').convert('RGB');dr=ImageDraw.Draw(im)
 for q in rows:
  if q['camera']!=i:continue
  x,y=q['markedXY'];a=q['previousProjectedX'];b=q['candidateProjectedX'];dr.ellipse((x-4,y-4,x+4,y+4),outline=(255,220,60),width=2);dr.line((a,y,x,y),fill=(255,42,65),width=2);dr.ellipse((b-4,y-4,b+4,y+4),outline=(35,245,150),width=2)
 im.save(O/f'source{i}-edge-diagnostic-private.jpg',quality=93)
