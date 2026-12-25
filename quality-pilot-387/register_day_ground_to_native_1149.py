"""Independent native 2026 panorama ground anchor for the recalibrated
pedestrian day mosaics. Use training-only panorama poses, semantic
road/pavement masks and shared fitted ground surface. Actual dusk appearance
may differ, so align static seams with CLAHE/SIFT, spatially constrained
matches, bounded transform and withheld match checks. Do not force a bridge
or blend incompatible colors. No public day reserve colors enter alignment.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'public-day-ground-1146';out=d/'native-anchor-1149';out.mkdir(exist_ok=True);r=json.load(open(d/'report-1146-public.json'));M=json.load(open('release382/Full-scene/scene-manifest.json'));step=r['gridM'];x0,z0,_,_=r['boundsXZ'];H,W=r['shape'];X,Z=np.meshgrid(x0+(np.arange(W)+.5)*step,z0+(np.arange(H)+.5)*step);a,b,c=M['pavement']['planeYXZ'];Y=a*X+b*Z+c
for q in M['pavement']['planeBands']:
 a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((Z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);Y=Y*(1-t)+(a*X+b*Z+c)*t
P=np.stack([X,Y,Z],-1);poses=json.load(open('capture/poses.json'))['poses'];V=sorted([q for q in poses if q['role']=='train'],key=lambda q:abs(q['cameraLocalM'][2]-119))[:9]
R=[];A=[];Q=[]
for q in V:
 C=np.asarray(q['cameraLocalM']);camR=np.asarray(q['rotationCameraToWorld']);ray=(P-C)@camR;dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-6)
 u=np.mod(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(ray[...,1],-1,1))/np.pi
 id=q['id'];im=np.asarray(Image.open(Path('native-route-train')/(id+'.jpg')).convert('RGB'));h,w=im.shape[:2];col=cv2.remap(im,(u*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);label=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));assert label.ndim==2
 valid=(label==0)|(label==1);valid=cv2.erode(valid.astype('u1'),np.ones((3,3),'u1'));lh,lw=valid.shape;a=cv2.remap(valid,(u*lw-.5).astype('f4'),(v*lh-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
 # down-facing close rays have best ground resolution; prevent shallow
 # far samples and semantic edges from becoming metric detail.
 cos=np.clip((C[1]-Y)/np.maximum(dist,1e-6),0,1);ok=a&(dist<24)&(dist>1)&(cos>.15)
 R.append(col.astype('f4')/255);A.append(ok);Q.append(np.where(ok,cos/(dist+.4),0).astype('f4'));print(id,int(ok.sum()),flush=True)
R=np.stack(R);A=np.stack(A);Q=np.stack(Q);num=A.sum(0);den=Q.sum(0);mean=(R*Q[...,None]).sum(0)/np.maximum(den[...,None],1e-8);e=(abs(R-mean[None])*A[...,None]).sum((0,3))/np.maximum(3*num,1);ok=(num>=2)&(e<.115);best=Q.argmax(0);rgb=np.take_along_axis(R,best[None,...,None],axis=0)[0];rgb=np.where(ok[...,None],rgb,0);Image.fromarray(np.uint8(np.dstack([rgb,ok])*255+.5)).save(out/'native-anchor-1149-private.png')
# Existing station local mosaics have a fixed within-station anchor;
# spatial inhibition rejects repetitive grout matches far from known geometry.
sift=cv2.SIFT_create(nfeatures=18000,contrastThreshold=.006,edgeThreshold=14);bf=cv2.BFMatcher(cv2.NORM_L2)
def features(rgb,mask):
 gray=cv2.cvtColor(np.uint8(rgb*255+.5),cv2.COLOR_RGB2GRAY);clahe=cv2.createCLAHE(3.,(12,16)).apply(gray);mask=cv2.erode(mask.astype('u1')*255,np.ones((9,9),'u1'));return sift.detectAndCompute(clahe,mask)
K,D=features(rgb,ok);print('native anchor features',len(K),flush=True)
rows=[];textures=[]
for index,k in enumerate(['A','B']):
 a=np.asarray(Image.open(d/'local-consensus-1147'/f'station-{k}-1147-private.png').convert('RGBA'),dtype='f4')/255;col=a[...,:3];m=a[...,3]>.5;kp,desc=features(col,m)
 if desc is None or D is None:continue
 print('station',k,len(kp),flush=True)
 # Descriptor distance among only physically nearby candidates (<2.5 m).
 # Mutual nearest and ratio against spatially adjacent other candidates.
 Xp=np.array([q.pt for q in kp],'f4');Yp=np.array([q.pt for q in K],'f4')
 from scipy.spatial import cKDTree
 ta=cKDTree(Yp);tb=cKDTree(Xp);radius=2.5/step
 def match(desc1,desc2,P1,tree):
  found={}
  for i,ids in enumerate(tree.query_ball_point(P1,radius)):
   if len(ids)<2:continue
   e=np.linalg.norm(desc2[ids]-desc1[i],axis=1);o=np.argsort(e)
   if e[o[0]]<.84*e[o[1]]:found[i]=ids[o[0]]
  return found
 f=match(desc,D,Xp,ta);rev=match(D,desc,Yp,tb);pairs=[(i,j) for i,j in f.items() if rev.get(j)==i];print('filtered',len(pairs),flush=True)
 if len(pairs)<18:rows.append({'station':k,'matches':len(pairs),'qualified':False,'reason':'insufficient spatial matches'});continue
 x=Xp[[i for i,j in pairs]];y=Yp[[j for i,j in pairs]]
 rng=np.random.default_rng(1149+index);tr=rng.random(len(x))<.77
 if tr.sum()<12 or (~tr).sum()<5:rows.append({'station':k,'matches':len(pairs),'qualified':False,'reason':'insufficient reserve'});continue
 A,inl=cv2.estimateAffinePartial2D(x[tr],y[tr],method=cv2.RANSAC,ransacReprojThreshold=4,maxIters=4000,confidence=.999,refineIters=20)
 if A is None:rows.append({'station':k,'matches':len(pairs),'qualified':False,'reason':'no robust transform'});continue
 e0=np.linalg.norm(x-y,axis=1);e1=np.linalg.norm(x@A[:,:2].T+A[:,2]-y,axis=1);scale=np.linalg.norm(A[:,0]);angle=np.degrees(np.arctan2(A[1,0],A[0,0]));cent=x.mean(0);shift=np.linalg.norm(A[:,:2]@cent+A[:,2]-cent)*step
 qual=bool(inl.sum()>=12 and np.median(e1[~tr])<np.median(e0[~tr]) and np.median(e1[~tr])<8 and .84<scale<1.16 and abs(angle)<8 and shift<2.5)
 row={'station':k,'matches':len(x),'trainInliers':int(inl.sum()),'reserveMatches':int((~tr).sum()),'reserveMedianBeforeCm':float(np.median(e0[~tr])*step*100),'reserveMedianAfterCm':float(np.median(e1[~tr])*step*100),'scale':float(scale),'rotationDeg':float(angle),'shiftMAtMatchCenter':float(shift),'qualified':qual,'matrix':A.tolist()};rows.append(row)
 if qual:
  C=cv2.warpAffine(np.uint8(col*255+.5),A,(W,H),flags=cv2.INTER_LINEAR);m2=cv2.warpAffine(m.astype('u1'),A,(W,H),flags=cv2.INTER_NEAREST)>0;im=np.dstack([C,np.uint8(m2)*255]);im[~m2]=0;Image.fromarray(im).save(out/f'station-{k}-native-registered-1149-private.png');textures.append((k,im))
print(rows,flush=True)
rep={'nativeTrainingCameras':len(V),'nativeAnchorAreaM2':float(ok.sum()*step**2),'nativeSourcesMeanRGBDisagreement':float(e[ok].mean()),'rows':rows,'qualifiedStations':len(textures),'limits':'Actual independent dusk native route training ortho from same ground geometry, semantic road/pavement masks, cross-source color consistency. Day station registration uses spatially constrained static feature matches only, no public reserve images. Different time, low ground contrast and repetition can prevent reliable match; unqualified candidates not selected.'};(out/'report-1149-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
