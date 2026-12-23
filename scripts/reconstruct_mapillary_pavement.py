"""Shared orthorectified pavement from five public 2026 panoramas.
Use joint near/far pose calibration, a provisional fitted plane, and
pairwise gray/color plus patch agreement. Reject inconsistent regions,
people and occlusion; do not fill unsupported ground in the measurement.
Output a static texture atlas with an alpha support mask."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('frames',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(3)
fit=json.load(open('data/reconstruction/mapillary-ground-network.json'))
if not fit['accepted']:raise SystemExit('Ground network not accepted')
pose=fit['poses'];C=np.array([v['cameraLocalM'] for v in pose],np.float32);R=np.array([v['rotationCameraToWorld'] for v in pose],np.float32);A,B,D=fit['planeYXZ']
step=.032;x0,x1=-2,18;z0,z1=-12,20;x,z=np.meshgrid(np.arange(x0,x1,step,dtype=np.float32),np.arange(z0,z1,step,dtype=np.float32));y=A*x+B*z+D;P=np.stack([x,y,z],-1);H,W=x.shape
def orthos(cs,rs):
 rows=[]
 for i,v in enumerate(pose):
  rgb=np.array(Image.open(a.frames/(v['id']+'.jpg')).convert('RGB'));q=(P-cs[i])@rs[i];dist=np.linalg.norm(q,axis=-1)
  u=np.arctan2(q[...,0],-q[...,2])%(2*np.pi)*2048/(2*np.pi);vv=np.arccos(np.clip(q[...,1]/dist,-1,1))*1024/np.pi
  col=cv2.remap(rgb,u.astype(np.float32),vv.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)/255
  g=col.mean(-1);sat=(col.max(-1)-col.min(-1))/np.maximum(col.max(-1),.01)
  mu=cv2.boxFilter(g,-1,(9,9));std=np.sqrt(np.maximum(cv2.boxFilter(g*g,-1,(9,9))-mu*mu,.0001));ng=(g-mu)/std
  mask=(vv>610)&(vv<954)&(dist<14)&(sat<.25)&(g>.20)&(g<.85)
  mask=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0
  rows.append((col,g,ng,std,mask,dist))
 return rows
def fuse(rows,include):
 best=np.full((H,W),np.inf,np.float32);color=np.zeros((H,W,3),np.float32);count=np.zeros((H,W),np.uint8);pairStats=[]
 for ii,i in enumerate(include):
  for j in include[ii+1:]:
   a,b=rows[i],rows[j];err=np.linalg.norm(a[0]-b[0],axis=-1)/np.sqrt(3);local=cv2.boxFilter(np.minimum(abs(a[2]-b[2]),2),-1,(9,9))
   valid=a[4]&b[4]&(err<.065)&(local<.65)
   # Detect near-object mismatches using agreement and patch support.
   valid&=(cv2.boxFilter(valid.astype(np.float32),-1,(5,5))>.50)
   count+=valid;score=err+.10*local+.004*np.minimum(a[5],b[5]);take=valid&(score<best)
   # Blend geometric consensus without averaging misaligned sources.
   w1=1/(.5+a[5]);w2=1/(.5+b[5]);combined=(a[0]*w1[...,None]+b[0]*w2[...,None])/(w1+w2)[...,None]
   color[take]=combined[take];best[take]=score[take];pairStats.append({'views':[pose[i]['id'],pose[j]['id']],'pixels':int(valid.sum())})
 good=np.isfinite(best);_,lab,st,_=cv2.connectedComponentsWithStats(good.astype(np.uint8));good=(lab>0)&(st[lab,cv2.CC_STAT_AREA]>=30)
 return color,good,count,pairStats
rows=orthos(C,R);color,good,count,stats=fuse(rows,list(range(5)))
# Only alpha where validated pair support. Erode 1 texel at uncertain borders.
alpha=cv2.erode(good.astype(np.uint8)*255,np.ones((3,3),np.uint8));color[alpha==0]=0
observed=alpha.copy()
# Fill ONLY small holes within already supported connected pavement patches;
# alpha 190 means inferred fill, while observed samples remain 255.
closed=cv2.morphologyEx(alpha,cv2.MORPH_CLOSE,np.ones((17,17),np.uint8))
inferred=(closed>0)&(alpha==0)
_,labels,ccstats,_=cv2.connectedComponentsWithStats(inferred.astype(np.uint8))
inferred=(labels>0)&(ccstats[labels,cv2.CC_STAT_AREA]<=1500)
rgb=np.uint8(np.clip(color,0,1)*255)
# Inpaint the full original missing mask, but publish only bounded holes.
rgb=cv2.inpaint(rgb,(alpha==0).astype(np.uint8)*255,4,cv2.INPAINT_TELEA)
rgb[~((alpha>0)|inferred)]=0;alpha=np.where(inferred,190,alpha).astype(np.uint8)
Image.fromarray(np.dstack((rgb,alpha))).save(a.out/'pavement-atlas.webp',quality=94,method=6)
support=np.uint8(np.clip(count,0,5)*51);Image.fromarray(support).save(a.out/'pavement-support.webp',lossless=True)
hold,holdmask,_,_=fuse(rows,[0,1,3,4]);test=holdmask&rows[2][4];holdError=float(np.median(abs(hold[test]-rows[2][0][test]))) if test.any() else None
report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0','planeYXZ':[A,B,D],'boundsXZ':[x0,z0,float(x[0,-1]+step),float(z[-1,0]+step)],'texelM':step,'dimensions':[W,H],'observedAreaM2':float((observed>0).sum()*step**2),'boundedInferredHoleAreaM2':float(inferred.sum()*step**2),'pairSupportAreaM2':float(good.sum()*step**2),'threeOrMorePairAreaM2':float((count>=3).sum()*step**2),'appearanceHoldoutPixels':int(test.sum()),'appearanceHoldoutMedianAbsoluteRGB':holdError,'pairs':stats,'limits':'Common provisional plane with relative pose fit, no surveyed datum. Gray/color and local patch consistency reject many moving objects; repeat paving and remaining static shadows can still introduce artifacts. Small enclosed gaps use explicitly lower-alpha inferred color interpolation; larger missing regions remain transparent.'}
a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='pairs'},indent=2))
