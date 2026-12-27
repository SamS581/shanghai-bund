"""Baked high-resolution fixed atlas on existing measured hotel wall
quads, using calibrated original panoramas and conservative geometry
visibility. New colors require agreement across separated training
views; previous atlas is fallback. Reserve photos never enter fit."""
import json,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(2)
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=Q['C'],Q['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));report={}
for f in sorted(O.glob('hotel-wall-*-visibility-private.npz')):
 key=f.name.split('hotel-wall-')[1].split('-visibility')[0];q=np.load(f);v=q['vertices'];U=v[1]-v[0];V=v[3]-v[0];N=q['normal'];W,H=q['targetSize'];xx,yy=np.meshgrid((np.arange(W)+.5)/W,1-(np.arange(H)+.5)/H);P=v[0]+xx[...,None]*U+yy[...,None]*V;old=cv2.imread(str(O/f'hotel-wall-{key}-prior-native-private.png'),cv2.IMREAD_UNCHANGED);assert old is not None
 if old.shape[2]==3:old=np.dstack([old,np.full(old.shape[:2],255,np.uint8)])
 old=cv2.resize(old,(W,H),interpolation=cv2.INTER_CUBIC);allrgb=[];weights=[];rows=[];vis=[]
 for j,i in enumerate(q['train']):
  im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[int(i)]['id']}.jpg"));assert im is not None
  d=P-C[i];dist=np.linalg.norm(d,axis=2);d/=dist[...,None];loc=d@R[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));u=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);y=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);rgb=cv2.remap(im,u,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  mask=cv2.resize(q['masks'][j],(W,H),interpolation=cv2.INTER_NEAREST);mask=cv2.erode(mask,np.ones((5,5),np.uint8)).astype(bool)
  b,g,r=np.moveaxis(rgb.astype(float),2,0);L=.0722*b+.7152*g+.2126*r
  # exclude obvious sky and foliage, retain dark stone/window detail.
  mask&=~((b>r+22)&(L>125));mask&=~((g>r*1.18)&(g>b*1.20)&(L<100));mask&=L>4
  cos=-(d@N);w=np.clip(cos,0,1)**2/np.maximum(dist,1)**2;weights.append(w);allrgb.append(rgb);vis.append(mask);rows.append(int(i))
  print(key,i,'candidate valid',int(mask.sum()),'mean view weight',float(w[mask].mean())if mask.any()else 0)
 A=np.array(allrgb,np.float32);M=np.array(vis,bool);weights=np.array(weights,np.float32)
 # Highest resolution/incidence view is fixed before comparing held-out.
 score=np.array([np.sum(w*m)for w,m in zip(weights,M)]);anchor=int(np.argmax(score));anchorImg=A[anchor].astype(np.uint8)
 # Robust small 2D translation across training views using high-pass
 # grayscale. Reject uncertain/large shifts; use actual geometry as base.
 def high(im):
  z=cv2.cvtColor(im.astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32);return z-cv2.GaussianBlur(z,(0,0),2.)
 ref=high(anchorImg);shifts=[]
 for j in range(len(A)):
  if j==anchor:shifts.append([0,0,1]);continue
  agree=M[anchor]&M[j]
  if agree.sum()<2000:shifts.append([0,0,0]);continue
  w=agree.astype(np.float32);dx,dy=(0.,0.)
  (dx,dy),resp=cv2.phaseCorrelate(ref*w,high(A[j])*w)
  if abs(dx)<=12 and abs(dy)<=12 and resp>.075:
   mat=np.array([[1,0,-dx],[0,1,-dy]],np.float32);A[j]=cv2.warpAffine(A[j],mat,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT);M[j]=cv2.warpAffine(M[j].astype(np.uint8),mat,(W,H),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(bool);weights[j]=cv2.warpAffine(weights[j],mat,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);shifts.append([float(dx),float(dy),float(resp)])
  else:shifts.append([0,0,float(resp)])
 # Preserve actual sharp source colors by choosing highest-quality sample
 # whose color is supported against at least one separated training view.
 # A median is only used to cross-check, not to blur the chosen atlas.
 med=np.nanmedian(np.where(M[...,None],A,np.nan),axis=0);diff=np.mean(np.abs(A-med[None]),axis=3);support=M&(diff<23);count=support.sum(0);ok=count>=2
 # A single coherent source view for the entire supported wall, not
 # patchwork selecting different camera colors at pixel boundaries.
 rgb=A[anchor].copy();ok=M[anchor]&(count>=2)&(diff[anchor]<31)
 # Retain prior for unsupported windows so alpha is not enlarged by
 # accidental canopy or sky at the edge. Agreement controls all new color.
 ok&=np.isfinite(rgb).all(2)
 confidence=cv2.GaussianBlur(ok.astype(np.float32),(0,0),1.0)*ok.astype(np.float32);out=old.copy();oldA=old[:,:,3]/255.;alpha=np.maximum(oldA,confidence);prem=old[:,:,:3]*oldA[...,None]*(1-confidence[...,None])+rgb*confidence[...,None];out[:,:,:3]=np.uint8(np.clip(prem/np.maximum(alpha[...,None],1e-6),0,255));out[:,:,3]=np.uint8(alpha*255)
 cv2.imwrite(str(O/f'hotel-wall-{key}-coherent-native-private.png'),out)
 report[key]={'priorDimensions':q['priorSize'].tolist(),'newDimensions':[int(W),int(H)],'trainingRows':rows,'anchorRow':rows[anchor],'smallTrainingAlignmentPx':shifts,'corroboratedTexels':int(ok.sum()),'targetTexels':int(W*H),'priorAlphaTexels':int((oldA>.5).sum()),'newAlphaTexels':int((alpha>.5).sum()),'reserveRows':q['reserves'].tolist()}
 print('RESULT',key,report[key])
(O/'hotel-coherent-wall-bake-public.json').write_text(json.dumps({'limits':'Native source colors mapped onto existing physical wall, ray visibility, conservative source agreement, single coherent source per physical face; training-only cross-view agreement, prior atlas fallback. Independent whole-photo checks required, no new geometry claim.','faces':report},indent=2))
