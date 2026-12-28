"""Build a bounded sharper real source facade appearance candidate on the
existing wall geometry. Training-only sparse architecture supports bound
texture coverage; reserve photos do not enter the bake. Preserve prior
atlas in unobserved regions, no invented photographic pixels."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];D=json.loads((R/'asia-club-training-camera-private.json').read_text());U=json.loads((R/'asia-club-atlas-audit-private.json').read_text());F=json.loads((R/'asia-club-facade-tracks-private.json').read_text());rows=[49,50,51,54,55,56];out={};sift=cv2.SIFT_create(nfeatures=3000,contrastThreshold=.013);bf=cv2.BFMatcher()
for g,a in D.items():
 name=a['material'];faces=U[name];corn={}
 for q in faces:
  for xyz,uv in zip(q['verticesXYZ'],q['uv']):corn[tuple(uv)]=np.array(xyz)
 P00=corn[(0.,0.)];du=corn[(1.,0.)]-P00;dv=corn[(0.,1.)]-P00;orig=np.asarray(Image.open(R/f'asia-club-wall{g}-prior-atlas-private.png').convert('RGB'));oh,ow=orig.shape[:2];w=1024;h=round(w*oh/ow);prior=cv2.resize(orig,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
 u,v=np.meshgrid((np.arange(w)+.5)/w,1-(np.arange(h)+.5)/h);world=P00+u[...,None]*du+v[...,None]*dv;P=world[...,[0,2,1]].copy();P[...,2]*=-1
 # Use training stereo-supported architecture region, without assuming
 # fitted alternate plane was validated. Current mesh plane stays fixed.
 pts=np.array(F[g]['points']);pts=pts[:,[0,2,1]].copy();pts[:,1]*=-1;rel=pts-P00
 su=rel@du/(du@du);sv=rel@dv/(dv@dv);hyp=np.c_[su*w,(1-sv)*h];valid=(su>0)&(su<1)&(sv>.18)&(sv<.99)
 bound=np.zeros((h,w),np.uint8)
 if valid.sum()>=3:cv2.fillConvexPoly(bound,cv2.convexHull(np.int32(np.rint(hyp[valid]))),1)
 bound=cv2.dilate(bound,np.ones((51,51),np.uint8));bound&=(v>.20)&(v<.97)
 views=[]
 for i in rows:
  im=cv2.imread(str(R/f'asia-club-wall{g}-training{i}-private.jpg'))[...,::-1];Ai=np.array(a['frame'][str(i)]);K=np.array(a['K']);d=(P-C[i])@Ai.T;x=d[...,0]/np.maximum(d[...,2],1e-6)*K[0,0]+K[0,2];y=d[...,1]/np.maximum(d[...,2],1e-6)*K[1,1]+K[1,2];rgb=cv2.remap(im,x.astype('float32'),y.astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype(np.float32)/255
  rr,gg,bb=rgb.transpose(2,0,1);l=rgb@np.array([.2126,.7152,.0722]);fol=(gg>rr*.91)&(gg>bb*1.10)&(l<.42);sky=(bb>rr*1.04)&(bb>gg*.98)&(l>.42);valid=(d[...,2]>2)&(x>=1)&(x<im.shape[1]-2)&(y>=1)&(y<im.shape[0]-2)&(bound>0)&(~fol)&(~sky)&(l>.025)
  views.append({'i':i,'rgb':rgb,'valid':valid,'score':int(valid.sum())})
 primary=max(views,key=lambda z:z['score']);ref=primary['rgb'];rm=primary['valid'];rf=cv2.cvtColor(np.uint8(np.clip(ref,0,1)*255),cv2.COLOR_RGB2GRAY);rk,rd=sift.detectAndCompute(rf,rm.astype('uint8')*255)
 aligned=[];fits=[]
 for item in views:
  img=item['rgb'];mask=item['valid'];fitting=None
  if item['i']!=primary['i'] and rd is not None and len(rd)>2:
   gray=cv2.cvtColor(np.uint8(np.clip(img,0,1)*255),cv2.COLOR_RGB2GRAY);k,d=sift.detectAndCompute(gray,mask.astype('uint8')*255)
   if d is not None and len(d)>2:
    pairs=bf.knnMatch(d,rd,k=2);P0=[];P1=[]
    for m,n in pairs:
     a0=np.array(k[m.queryIdx].pt);b0=np.array(rk[m.trainIdx].pt)
     if m.distance<.75*n.distance and np.linalg.norm(a0-b0)<70:P0.append(a0);P1.append(b0)
    if len(P0)>=8:
     T,ins=cv2.estimateAffinePartial2D(np.array(P0),np.array(P1),method=cv2.RANSAC,ransacReprojThreshold=5,maxIters=3000)
     if T is not None:
      sc=np.linalg.norm(T[:,:2],axis=0).mean();rot=np.rad2deg(np.arctan2(T[1,0],T[0,0]));tr=np.linalg.norm(T[:,2])
      if .94<sc<1.06 and abs(rot)<3.5 and tr<65 and int(ins.sum())>=7:
       img=cv2.warpAffine(img,T,(w,h),flags=cv2.INTER_LINEAR);mask=cv2.warpAffine(mask.astype('uint8'),T,(w,h),flags=cv2.INTER_NEAREST)>0;fitting={'inliers':int(ins.sum()),'scale':float(sc),'absoluteRotationDeg':float(abs(rot)),'translationPx':float(tr)}
  fits.append({'row':item['i'],'validTexels':int(mask.sum()),'alignment':fitting})
  aligned.append(np.where(mask[...,None],img,np.nan))
 stack=np.stack(aligned);support=np.isfinite(stack[...,0]).sum(0);med=np.nanmedian(stack,axis=0);delta=np.nanmean(np.abs(stack-med),axis=-1);dis=np.nanmedian(delta,axis=0);best=np.nanargmin(np.where(np.isfinite(delta),delta,999),axis=0);pick=np.take_along_axis(stack,best[None,...,None],axis=0)[0]
 # Prefer the sharp primary source where it agrees with independent views;
 # otherwise best agreeing observation. Never fill a missing texel.
 prim=np.mean(np.abs(ref-med),axis=-1);good=(support>=3)&(dis<.095)&(bound>0)&np.all(np.isfinite(med),axis=-1);color=np.where((rm&(prim<.09))[...,None],ref,pick);color=np.nan_to_num(color,nan=0.)
 alpha=cv2.distanceTransform(good.astype(np.uint8),cv2.DIST_L2,5);alpha=np.minimum(alpha/12,1)*.88
 alphaHi=cv2.resize(alpha.astype(np.float32),(ow,oh),interpolation=cv2.INTER_LINEAR);colorHi=cv2.resize(color.astype(np.float32),(ow,oh),interpolation=cv2.INTER_CUBIC);result=orig.astype(np.float32)/255*(1-alphaHi[...,None])+colorHi*alphaHi[...,None];out8=np.uint8(np.rint(np.clip(result,0,1)*255));out8[alphaHi==0]=orig[alphaHi==0];cv2.imwrite(str(R/f'asia-club-wall{g}-native-atlas-candidate-private.png'),out8[...,::-1]);cv2.imwrite(str(R/f'asia-club-wall{g}-native-atlas-support-private.png'),np.uint8(alphaHi*255))
 out[g]={'workingPixels':[w,h],'outputPixels':[ow,oh],'primaryTrainingRow':primary['i'],'trainingViews':len(views),'stereoBoundTexels':int(bound.sum()),'threeViewConsensusTexels':int(good.sum()),'fractionAtlas':float(good.mean()),'meanBlendWeight':float(alpha.mean()),'alignments':fits};print(g,out[g],flush=True)
(R/'asia-club-native-atlas-public.json').write_text(json.dumps({'limits':'Training-only source-reprojection texture, current model wall planes retained; alignment and selective consensus only. Existing atlas kept outside corroborated texels, no source holdout used. Dusk color includes actual source illumination, not intrinsic albedo.','walls':out},indent=2))
