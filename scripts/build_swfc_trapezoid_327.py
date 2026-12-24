"""Physically open SWFC trapezoid from triangulated front-rim corners.
Fit a constrained approximate extrusion depth and rim offset to TRAINING
views only; retain no guessed closed plate in the aperture. Evaluate by
whole-photo withheld overlays and then run photographic projection."""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
a=json.load(open('swfc-aperture-325/aperture.json'));A=np.array(a['planarCornersM']);axis=np.array(a['centerXZ']);t=np.array(a['tangentXZ']);normal=np.array(a['outwardDepthXZ']);yt=a['topY'];yb=a['bottomY'];roof=json.load(open('three-towers-320/triangulated.json'))['SWFCroof']['worldM'][1];minY=260.
x=(A[:,[0,2]]-axis)@t
# World-coordinate planar frame with four actual measured rim corners.
# Outer widths are explicitly approximate from the actual visible silhouette.
uTL,uTR,uBR,uBL=x;outerL=min(uTL,uBL)-8.;outerR=max(uTR,uBR)+8.
# Outer shaft base is broad, upper aperture narrower.
def outer_u(y):
 if y<=yb:
  w=1.+.12*(yb-y)/(yb-minY)
 else:w=1.
 return outerL*w,outerR*w
def mesh(depth,offset,wscale=1.,hscale=1.):
 # Feature triangulation measures the apparent visible hole; finite depth
 # can hide part of a front opening, so fit bounded larger front rim.
 pp=[];ff=[]
 cy=(yt+yb)/2;yt2=cy+(yt-cy)*hscale;yb2=cy+(yb-cy)*hscale
 tc=(uTL+uTR)/2;bc=(uBL+uBR)/2;tl=tc+(uTL-tc)*wscale;tr=tc+(uTR-tc)*wscale;br=bc+(uBR-bc)*wscale;bl=bc+(uBL-bc)*wscale
 # Preserve at least a 4m frame on both sides.
 if min(tl,bl)<outerL+4 or max(tr,br)>outerR-4 or yt2>roof-6:return None,None,None

 def world(u,y,d):
  xz=axis+t*u+normal*(d+offset)
  return np.array([xz[0],y,xz[1]])
 def quad(q):
  idx=len(pp);pp.extend(q);ff.extend([[idx,idx+1,idx+2],[idx,idx+2,idx+3]])
 def face(d):
  L0,R0=outer_u(minY);LB,RB=outer_u(yb2);LT,RT=outer_u(yt2);LR,RR=outer_u(roof)
  # Lower body, two side pillars, top beam; no faces across opening.
  quad([world(L0,minY,d),world(R0,minY,d),world(RB,yb2,d),world(LB,yb2,d)])
  quad([world(LB,yb2,d),world(bl,yb2,d),world(tl,yt2,d),world(LT,yt2,d)])
  quad([world(br,yb2,d),world(RB,yb2,d),world(RT,yt2,d),world(tr,yt2,d)])
  quad([world(LT,yt2,d),world(RT,yt2,d),world(RR,roof,d),world(LR,roof,d)])
 face(0.);face(depth)
 # Outer side panels follow the same taper; top roof, then real inner
 # aperture surfaces connecting the front and back rims.
 for y0,y1 in zip([minY,yb2,yt2],[yb2,yt2,roof]):
  l0,r0=outer_u(y0);l1,r1=outer_u(y1)
  quad([world(l0,y0,0),world(l0,y0,depth),world(l1,y1,depth),world(l1,y1,0)])
  quad([world(r0,y0,0),world(r0,y0,depth),world(r1,y1,depth),world(r1,y1,0)])
 l,r=outer_u(roof);quad([world(l,roof,0),world(r,roof,0),world(r,roof,depth),world(l,roof,depth)])
 rim=[(tl,yt2),(tr,yt2),(br,yb2),(bl,yb2)]
 for q,r in zip(rim,rim[1:]+rim[:1]):
  quad([world(*q,0),world(*r,0),world(*r,depth),world(*q,depth)])
 front=np.array([world(*q,0) for q in rim])
 return np.array(pp,'f4'),np.array(ff,'u4'),front
meta=json.load(open('three-towers-320/crop-records.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};xy=np.array([[[97,181],[129,180],[126,201],[102,202]],[[111,185],[143,184],[139,205],[116,207]],[[115,191],[149,187],[143,207],[121,211]],[[123,203],[160,199],[155,218],[130,221]],[[140,210],[174,205],[170,226],[146,228]],[[153,220],[185,213],[179,233],[159,238]]],dtype=float)
def project(P,r,q):
 W,H=r['size'];C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld']);v=(P-C)@Q;dep=np.linalg.norm(v,axis=1);u=(np.arctan2(v[:,0],-v[:,2])%(2*np.pi))*W/(2*np.pi)-.5;y=(.5-np.arcsin(np.clip(v[:,1]/dep,-1,1))/np.pi)*H-.5;cx=(r['crop'][0]+r['crop'][2])/2;u=(u-cx+W/2)%W-W/2+cx;return np.stack([u-r['crop'][0],y-r['crop'][1]],1)
def mask_hole(p,f,front,r,q,shape):
 uv=np.rint(project(p,r,q)).astype('i4');solid=np.zeros(shape,'u1')
 for tri in f:cv2.fillConvexPoly(solid,uv[tri],1)
 hole=np.zeros(shape,'u1');cv2.fillConvexPoly(hole,np.rint(project(front,r,q)).astype('i4'),1)
 return (hole>0)&(solid==0),solid
shapes=[np.asarray(Image.open(f'three-towers-320/train-{j}.jpg')).shape[:2] for j in range(6)]
obs=[]
for j,shape in enumerate(shapes):
 mask=np.zeros(shape,'u1');cv2.fillConvexPoly(mask,np.rint(xy[j]).astype('i4'),1);obs.append(mask>0)
scores=[]
for depth in [18.,23.,28.,33.]:
 for offset in [-18.,-12.,-6.,0.]:
  for ws in [1.,1.08,1.16,1.24]:
   for hs in [1.,1.12,1.24]:
    p,f,front=mesh(depth,offset,ws,hs);ious=[]
    if p is None:continue
    for j,r in enumerate(meta):
     q=poses[r['photoId']];assert q['role']=='train';h,_=mask_hole(p,f,front,r,q,shapes[j]);ious.append(float((h&obs[j]).sum()/max(1,(h|obs[j]).sum())))
    scores.append((np.mean(ious),depth,offset,ws,hs,ious))
score,depth,offset,ws,hs,ious=max(scores,key=lambda r:r[0]);p,f,front=mesh(depth,offset,ws,hs)
# Tessellate faces to ~2.5m for real vertex fallback; projection can retain
# full native source detail independent of tessellation density.
P=[];F=[]
for ix in f:
 u,v,w=p[ix];k=max(1,int(np.ceil(max(np.linalg.norm(v-u),np.linalg.norm(w-u),np.linalg.norm(w-v))/2.5)));ids={}
 for i in range(k+1):
  for j in range(k+1-i):ids[i,j]=len(P);P.append(u+(v-u)*i/k+(w-u)*j/k)
 for i in range(k):
  for j in range(k-i):
   F.append([ids[i,j],ids[i+1,j],ids[i,j+1]])
   if j<k-i-1:F.append([ids[i+1,j],ids[i+1,j+1],ids[i,j+1]])
out=Path('swfc-aperture-327');out.mkdir(exist_ok=True);np.savez_compressed(out/'geometry.npz',vertices=np.array(P,'f4'),triangles=np.array(F,'u4'),frontCorners=front)
rep={'extrusionDepthM':depth,'rimOffsetM':offset,'frontOpeningWidthScale':ws,'frontOpeningHeightScale':hs,'trainingOpeningIoU':float(score),'perViewIoU':ious,'vertices':len(P),'triangles':len(F),'limits':'Training-only hole silhouette fit of approximate physical extrusion, front rim triangulated, outer shaft widths/hidden geometry approximate. No hidden lower base or holdout fitting.'};(out/'report.json').write_text(json.dumps(rep,indent=2))
# Reference actual whole-photo withheld apertures visual overlay. No tuning.
hold=sorted([q for q in poses.values() if q['role']=='holdout'],key=lambda q:q['cameraLocalM'][2]);grid=Image.new('RGB',(960,390),'#242424');D=ImageDraw.Draw(grid)
for j,k in enumerate([5,15,25]):
 q=hold[k];C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld'])
 with Image.open('full-originals/'+q['id']+'.jpg') as im:
  W,H=im.size;v=(front-C)@Q;n=np.linalg.norm(v,axis=1);u=np.arctan2(v[:,0],-v[:,2])%(2*np.pi)*W/(2*np.pi)-.5;y=(.5-np.arcsin(v[:,1]/n)/np.pi)*H-.5;cx=np.median(u);u=(u-cx+W/2)%W-W/2+cx;x0=int(u.min())-18;x1=int(u.max())+18;y0=int(y.min())-20;y1=int(y.max())+20;xx=np.arange(x0,x1)%W;I=np.array(im.convert('RGB'))[y0:y1][:,xx].copy()
 r={'size':[W,H],'crop':[x0,y0,x1,y1]};h,solar=mask_hole(p,f,front,r,q,I.shape[:2]);c,_=cv2.findContours(h.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);overlay=I.copy();cv2.drawContours(overlay,c,-1,(50,255,70),1)
 for i,(im,label) in enumerate([(I,'Reference aperture'),(overlay,'Calibrated open hole')]):
  tile=Image.fromarray(im);tile=tile.resize((tile.width*3,tile.height*3),Image.Resampling.NEAREST);tile.thumbnail((155,340));x=j*320+i*160;grid.paste(tile,(x+(160-tile.width)//2,35));D.text((x+3,6),label,fill='white');D.text((x+3,22),f'Withheld {k}',fill='white')
grid.save(out/'heldout-opening.jpg',quality=92);print(rep)
