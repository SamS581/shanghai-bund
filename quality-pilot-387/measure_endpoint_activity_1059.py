"""Anonymous relative visitor density from TRAIN source person/rider masks.
Back-project connected silhouette bottom centers to provisional exterior grade.
Crowd overlap, occlusion and inaccurate ground constrain this to relative
density hints; no tracking or source identities."""
import cv2,json,numpy as np
from PIL import Image
from pathlib import Path
p=Path(__file__).resolve().parent;d=p/'endpoint-native-1044';out=p/'endpoint-surface-1052'
V=[q for q in json.load(open(d/'views-1044-private.json')) if q['role']=='train'];plans=json.load(open(out/'plan-1052-private.json'))['plans']
rows=[];summary=[]
for direction,sign in [('north',-1),('south',1)]:
 S=np.asarray(plans[direction]['stationsM']);z0=S[0,0];dist=abs(S[:,0]-z0);D=dist[-1]
 edges=np.r_[np.arange(0,min(100,D),10),min(100,D)];C0=np.zeros((len(edges)-1,3))
 for q in [q for q in V if q['heading']==direction]:
  L=np.asarray(Image.open(d/(q['name']+'-labels-private.png')));mask=np.isin(L,[11,12]).astype('u1')
  n,cc,stats,cent=cv2.connectedComponentsWithStats(mask,8);centers=[]
  for k,(x,y,w,h,A) in enumerate(stats[1:],1):
   if A<28 or h<12 or h>380 or w>3*h or y+h<425 or y+h>=849:continue
   # Use actual lower foreground mask pixels; do not assume identity.
   ys,xs=np.where(cc[y:y+h,x:x+w]==k)
   near=ys>=h-max(3,h//9);u=x+float(np.median(xs[near]));v=y+h-.5
   ray=np.array([(u-700)/q['F'],(v-425)/q['F'],1.])@np.asarray(q['R']);C=np.asarray(q['C'])
   if ray[1]>=-.018:continue
   t=(float(S[0,3])-C[1])/ray[1];P=C+t*ray;dist0=(P[2]-z0)*sign
   if not 0<dist0<edges[-1] or t>130:continue
   lo=np.interp(dist0,dist,S[:,1]);hi=np.interp(dist0,dist,S[:,2])
   if not lo+.15<P[0]<hi-.15:continue
   f=(P[0]-lo)/(hi-lo);k0=int(np.searchsorted(edges,dist0,side='right')-1)
   if 0<=k0<len(edges)-1:C0[k0,min(2,int(f*3))]+=1
   centers.append([float(dist0),float(f)])
  rows.append({'case':q['name'],'visibleConnectedComponentCenters':len(centers),'provisionalRelativeCoordinates':centers})
 # A single recognizable blob is not a person count; repeated samples are
 # not deduplicated. Use shape to distribute candidate synthetic visitors.
 avg=C0/6
 summary.append({'direction':direction,'bandEdgesM':edges.tolist(),'meanVisibleComponentsPerTrainingView':avg.tolist(),'observations':int(C0.sum()),'limits':'Merged/occluded moving silhouettes mean these are relative source evidence only, not exact population or trajectories.'})
(out/'endpoint-activity-1059-public.json').write_text(json.dumps({'directions':summary,'limits':'Training labels only. Holdout no fit; no actual persons or identities reconstructed. Candidate generic crowd must remain outside original walk and independently tested.'},indent=2))
(out/'endpoint-activity-1059-private.json').write_text(json.dumps(rows,indent=2))
print(summary)
