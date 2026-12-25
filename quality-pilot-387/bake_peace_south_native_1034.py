"""Native dusk texture on the existing Peace Hotel southern side plane.
One high-quality primary view retains real window detail. Multiple training
views verify stable structural correlation; dusk window states vary, so no
per-pixel averaging. Unseen areas remain transparent."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(1);p=Path(__file__).resolve().parent/'peace-body-1022';Q={q['name']:q for q in json.load(open(p/'views-1022-private.json'))};polys={'train--114':[(205,552),(498,427),(498,775),(195,787)],'train--95':[(225,530),(513,433),(510,745),(217,757)],'train--136':[(326,571),(493,433),(491,775),(318,790)],'train--75':[(390,458),(530,438),(530,717),(390,731)]}
# Exact existing frontmost rectangle, not a new inferred plane; fit 1024
# brought only 2.15% improvement, insufficient reason to deform the building.
a=np.array([-82.74,0.,-144.57]);b=np.array([-213.40,0.,-117.75]);T=b-a;L=np.linalg.norm(T);T/=L;N=np.cross([0,1,0],T);N/=np.linalg.norm(N)
assert N[2]>0
u0,u1=3.5,65.;v0,v1=3.5,37.;W,H=1000,760
U,V=np.meshgrid(np.linspace(u0,u1,W),np.linspace(v1,v0,H));O=a.copy();O[1]=0;P=O+U[...,None]*T+V[...,None]*[0,1,0]
colors=[];visible=[];gray=[];keys=list(polys)
for k in keys:
 q=Q[k];im=np.array(Image.open(p/(k+'-private.png')).convert('RGB'));h,w=q['shape'];poly=np.array(polys[k],'i4');mask=np.zeros((h,w),'u1');cv2.fillPoly(mask,[poly],1);mask=cv2.erode(mask,np.ones((5,5),'u1'))
 C=np.array(q['C']);R=np.array(q['R']);Z=(P-C)@R.T;u=(q['F']*Z[...,0]/Z[...,2]+w/2-.5).astype('f4');v=(q['F']*Z[...,1]/Z[...,2]+h/2-.5).astype('f4')
 A=cv2.remap(im,u,v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT);B=cv2.remap(mask,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
 colors.append(np.clip(A,0,255));visible.append(B);gray.append(cv2.cvtColor(A,cv2.COLOR_RGB2GRAY).astype('f4')/255.)
C=np.stack(colors);M=np.stack(visible);G=np.stack(gray)
# Correlation of lowpass normalized structure over an approximately 0.6m
# patch, plus corroborated masonry similarity. Window light switching is
# allowed only when a neighboring patch still supports the structural layout.
def box(a):return cv2.boxFilter(a,-1,(19,19),normalize=True)
votes=np.zeros_like(M,'u1')
for i in range(len(keys)):
 for j in range(len(keys)):
  if i==j:continue
  A=G[i];B=G[j];am=box(A);bm=box(B);cov=box(A*B)-am*bm;va=np.maximum(box(A*A)-am*am,0);vb=np.maximum(box(B*B)-bm*bm,0);ncc=cov/np.sqrt(va*vb+.00002)
  color=np.abs(C[i].astype('f4')-C[j]).mean(-1)
  okay=M[i]&M[j]&((ncc>.24)|((color<24)&(va<.004)&(vb<.004)))
  votes[i]+=okay
# Keep one consistent source per face. Use primary where independently
# corroborated; alternative views fill only explicit strictly supported holes.
good=(votes>0)&M;priority=np.array([1.25,1.15,1.0,.80])[:,None,None];idx=np.argmax(good*priority,axis=0);valid=good.any(0);primary=0;idx=np.where(good[primary],primary,idx)
# Prevent tiny isolated patches; narrow feather only; do not fill dark holes.
nc,labels,s,_=cv2.connectedComponentsWithStats(valid.astype('u1'),8);keep=np.zeros(nc,bool);keep[1:]=s[1:,4]>120;valid=keep[labels]
direct=valid.copy()
# Structural support can surround a bright window while its exact occupancy/
# intensity differs across cameras. Fill only fully enclosed holes with the
# original primary photo, no image synthesis or extrapolation. They are
# explicitly marked as inferred support, not direct agreement.
n,labels,ss,_=cv2.connectedComponentsWithStats((~valid).astype('u1'),8)
fill=np.zeros_like(valid)
for j in range(1,n):
 x,y,w,h,area=ss[j]
 if x==0 or y==0 or x+w==W or y+h==H or area>900 or max(w,h)>70:continue
 q=labels==j
 if np.all(M[0][q]) and np.all(M[1:][:,q].any(0)):fill|=q
valid|=fill;idx[fill]=0
alpha=np.clip(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/4,0,1)
rgb=np.take_along_axis(C,idx[None,:,:,None],axis=0)[0];I=Image.fromarray(np.dstack([rgb, np.uint8(alpha*255)]));I.save(p/'peace-south-body-1034-rgba.png')
proof=Image.new('RGB',(W,H),(44,54,65));proof.paste(I,(0,0),I);proof.save(p/'peace-south-body-1034-proof-private.jpg',quality=94)
report={'planeOriginM':O.tolist(),'axisWorld':T.tolist(),'normalWorld':N.tolist(),'uBoundsM':[u0,u1],'vBoundsM':[v0,v1],'imageSize':[W,H],'supportedTexels':int(direct.sum()),'smallEnclosedPrimaryPhotoFillTexels':int(fill.sum()),'coverage':float(valid.mean()),'sourceContributions':{k:int(((idx==i)&valid).sum()) for i,k in enumerate(keys)},'primarySource':keys[primary],'limits':'Native calibrated multi-view training patch projection on existing planar south side wall. One source per texel, no blending, structural patch agreement across at least two photographs, window illumination may vary. Bounded fully enclosed holes use unaltered primary photo, separately labeled inferred support. No lower street people or vehicles. Actual new-view render required.'}
(p/'peace-south-body-1034-public.json').write_text(json.dumps(report,indent=2));print(report)
