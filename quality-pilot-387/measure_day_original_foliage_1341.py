"""Original-resolution TRAIN daytime foliage observations, independent of the
dusk leaf material. Calibrated pedestrian-height images from two stations.
Sparse matched structure is measured (not visual hull truth); green palette
is observed radiance, not absolute physical leaf reflectance. No heldout
image accessed. CC BY-SA 4.0 Mapillary / filipb."""
import json,cv2,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
from scipy.spatial import cKDTree
cv2.setNumThreads(2)
p=Path('quality-pilot-387');root=p/'north-context-1016/active-day-1104';out=root/'day-original-foliage-1341';out.mkdir(exist_ok=True)
Q=json.load(open(p/'day-train-pose-1140/source-poses-1140-private.json'));sources=json.load(open(root/'original-day-ground-1334/manifest-private.json'));E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3.-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
# Region boundaries in the 400x300 inspection thumbnails, before any matching.
# The third and fourth source contain only a small tree at the extreme left.
# Crop conservatively above the wall, excluding historic stone/façade.
polys=[
 [(0,72),(16,67),(35,68),(48,64),(68,72),(88,88),(102,106),(111,122),(134,136),(141,154),(116,161),(73,161),(0,161)],
 [(0,54),(10,49),(26,77),(44,102),(65,114),(78,123),(89,143),(70,160),(0,160)],
 [(0,97),(18,101),(36,111),(51,125),(65,153),(39,158),(0,158)],
 [(0,108),(12,125),(19,143),(17,153),(0,153)],
 [(0,117),(21,119),(42,127),(51,143),(49,155),(0,157)],
 [(0,76),(13,72),(33,83),(54,97),(73,106),(85,123),(96,146),(78,169),(0,169)]]
S=[];canvas=Image.new('RGB',(1200,640),'#242424');dr=ImageDraw.Draw(canvas)
for q in sources:
 i=q['sourceIndex'];assert q['role']=='train' and q['matchedExistingSource'];im=np.asarray(Image.open(root/'original-day-ground-1334'/q['filename']).convert('RGB'));h,w=im.shape[:2];assert (w,h)==(4032,3024)
 # Full native RGB palette, with green ratio and intensity to exclude sky/stone.
 roi=np.zeros((h,w),'u1');cv2.fillPoly(roi,[np.int32(np.asarray(polys[i])*[w/400,h/300])],255)
 rgb=im.astype('f4')/255;R,G0,B=rgb.transpose(2,0,1);lum=rgb@np.array([.2126,.7152,.0722]);green=(roi>0)&(G0>R*.97)&(G0>B*1.13)&(G0-B>.018)&(lum>.035)&(lum<.49)
 # Slightly erode to ensure accepted colors belong to leaves not a sky edge.
 green=cv2.erode(green.astype('u1'),np.ones((3,3),'u1'))>0
 pix=rgb[green];assert len(pix)>1000,(i,len(pix))
 # Preserve separate source distributions; larger crops do not dominate.
 rng=np.random.default_rng(1341+i);a=pix[rng.choice(len(pix),min(12000,len(pix)),replace=False)]
 gray=cv2.cvtColor(cv2.resize(im,(2016,1512),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)
 mask=cv2.resize((green*255).astype('u1'),(2016,1512),interpolation=cv2.INTER_NEAREST);mask=cv2.erode(mask,np.ones((3,3),'u1'))
 detector=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.011,edgeThreshold=13);kp,de=detector.detectAndCompute(gray,mask)
 pose=Q[str(i)];K=np.asarray(pose['Knormalized'])*[2016,1512,2016,1512]
 S.append(dict(i=i,C=np.asarray(pose['C']),R=np.asarray(pose['R']),K=K,kp=np.array([k.pt for k in kp]),desc=de,rgb=im,palette=a,maskPixels=int(green.sum())))
 J=Image.fromarray(np.where(green[...,None],im,(im*.23).astype('u1')));J.thumbnail((400,300));x=i%3*400;y=i//3*320;canvas.paste(J,(x,y));dr.text((x+5,y+302),f'Train {i}: {len(kp)} texture features',fill='white');print(i,len(kp),int(green.sum()),flush=True)
canvas.save(out/'source-foliage-mask-1341-private.jpg',quality=94)
bf=cv2.BFMatcher(cv2.NORM_L2);rows=[];allP=[];allC=[];allPair=[]
def ray(s,k):
 u,v=s['kp'][k].T;fx,fy,cx,cy=s['K'];d=np.stack([(u-cx)/fx,(v-cy)/fy,np.ones(len(k))],-1)@s['R'];return d/np.linalg.norm(d,axis=1,keepdims=True)
def proj(s,P):
 a=(P-s['C'])@s['R'].T;fx,fy,cx,cy=s['K'];return np.stack([fx*a[:,0]/a[:,2]+cx,fy*a[:,1]/a[:,2]+cy],-1)
for a in S:
 for b in S:
  if b['i']<=a['i']:continue
  base=np.linalg.norm(a['C']-b['C'])
  if base<.17:continue
  if a['desc'] is None or b['desc'] is None:continue
  m1=bf.knnMatch(a['desc'],b['desc'],k=2);m2=bf.knnMatch(b['desc'],a['desc'],k=2);rev={x.queryIdx:x.trainIdx for z in m2 if len(z)==2 for x,y in [z] if x.distance<.74*y.distance}
  pairs=np.asarray([(x.queryIdx,x.trainIdx) for z in m1 if len(z)==2 for x,y in [z] if x.distance<.74*y.distance and rev.get(x.trainIdx)==x.queryIdx])
  if len(pairs)<3:continue
  u=ray(a,pairs[:,0]);v=ray(b,pairs[:,1]);d=b['C']-a['C'];uv=(u*v).sum(1);den=1-uv**2;A=(u@d-uv*(v@d))/np.maximum(den,1e-8);B=(uv*(u@d)-v@d)/np.maximum(den,1e-8);X=a['C']+A[:,None]*u;Y=b['C']+B[:,None]*v;P=(X+Y)/2
  ep=np.maximum(np.linalg.norm(proj(a,P)-a['kp'][pairs[:,0]],axis=1),np.linalg.norm(proj(b,P)-b['kp'][pairs[:,1]],axis=1));rel=P[:,1]-gy(P[:,0],P[:,2]);left=np.interp(P[:,2],E[:,0],E[:,1])+np.interp(P[:,2],E[:,0],E[:,2]);margin=left-P[:,0]
  ia=np.rint(a['kp'][pairs[:,0]]*2).astype(int);ib=np.rint(b['kp'][pairs[:,1]]*2).astype(int);CA=a['rgb'][ia[:,1],ia[:,0]].astype('f4')/255;CB=b['rgb'][ib[:,1],ib[:,0]].astype('f4')/255;ce=abs(CA-CB).mean(1)
  ok=(A>2)&(B>2)&(A<90)&(B<90)&(ep<2.2)&(den>np.sin(np.radians(.55))**2)&(rel>1.1)&(rel<24)&(margin>.75)&(margin<42)&(P[:,2]>40)&(P[:,2]<145)&(ce<.12)
  if ok.any():allP.append(P[ok]);allC.append((CA[ok]+CB[ok])/2);allPair.extend([(a['i'],b['i'])]*ok.sum())
  rows.append({'a':a['i'],'b':b['i'],'baselineM':float(base),'mutualMatches':len(pairs),'qualified':int(ok.sum()),'medianReprojectionPx':float(np.median(ep[ok])) if ok.any() else None,'medianRayGapM':float(np.median(np.linalg.norm(X-Y,axis=1)[ok])) if ok.any() else None});print(rows[-1],flush=True)
P=np.concatenate(allP) if allP else np.empty((0,3));colors=np.concatenate(allC) if allC else np.empty((0,3));pairs=np.asarray(allPair).reshape(-1,2);np.savez_compressed(out/'matched-day-foliage-1341-private.npz',positions=P,colors=colors,pairs=pairs)
# Color palette: equal-weight per camera empirical quantiles, training only.
palette=np.stack([q['palette'] for q in S]);Y=palette@np.array([.2126,.7152,.0722]);flat=palette.reshape(-1,3);L=Y.ravel();edges=np.quantile(L,np.linspace(0,1,7));col=[np.median(flat[(L>=lo)&(L<=hi)],axis=0).tolist() for lo,hi in zip(edges[:-1],edges[1:])]
rep={'sourceRows':[{'source':a['i'],'greenPixelsNative':a['maskPixels'],'siftKeypointsAtHalfNative':len(a['kp']),'nativeGreenMedianRGB':np.median(a['palette'],axis=0).tolist()} for a in S],'pairRows':rows,'qualifiedPairObservations':len(P),'crossStationObservations':int(np.sum((pairs[:,0]<3)&(pairs[:,1]>=3))) if len(P) else 0,'radiancePaletteRGB':col,'limits':'Conservative manual TRAIN-only tree areas and green mask; palette is radiance not calibrated physical albedo, sparse triangulated matches are not a measured dense leaf canopy. Frozen independent appearance views remain unused.'};(out/'report-1341-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
