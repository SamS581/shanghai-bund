"""Bake currently captured dusk color to lower physical shaft planes.
Only visible and at least two-view color-supported texels have opacity.
Unsupported pixels remain transparent over the underlying physical mesh.
"""
import json,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(2)
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=Q['C'],Q['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));report={}
for f in sorted(O.glob('hotel-dusk-lower-*-visibility-private.npz')):
 key=f.name.split('hotel-dusk-lower-')[1].split('-visibility')[0];q=np.load(f);v=q['vertices'];U=v[1]-v[0];V=v[3]-v[0];N=q['normal'];W,H=q['targetSize'];xx,yy=np.meshgrid((np.arange(W)+.5)/W,1-(np.arange(H)+.5)/H);P=v[0]+xx[...,None]*U+yy[...,None]*V;A=[];M=[];weights=[];rows=[]
 for j,i in enumerate(q['train']):
  im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[int(i)]['id']}.jpg"));assert im is not None
  d=P-C[i];dist=np.linalg.norm(d,axis=2);d/=dist[...,None];loc=d@R[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));u=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);y=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);rgb=cv2.remap(im,u,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  mask=cv2.resize(q['masks'][j],(W,H),interpolation=cv2.INTER_NEAREST);mask=cv2.erode(mask,np.ones((5,5),np.uint8)).astype(bool);b,g,r=np.moveaxis(rgb.astype(float),2,0);L=.0722*b+.7152*g+.2126*r;mask&=~((b>r+22)&(L>125));mask&=~((g>r*1.13)&(g>b*1.15)&(L<130));mask&=L>4
  cos=-(d@N);weight=np.clip(cos,0,1)**2/np.maximum(dist,1)**2;A.append(rgb);M.append(mask);weights.append(weight);rows.append(int(i));print(key,i,int(mask.sum()),flush=True)
 A=np.array(A,np.float32);M=np.array(M,bool);weights=np.array(weights,np.float32);anchor=int(np.argmax([np.sum(w*m)for w,m in zip(weights,M)]));anchorImg=A[anchor].astype(np.uint8)
 def high(im):
  z=cv2.cvtColor(im.astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32);return z-cv2.GaussianBlur(z,(0,0),2.)
 ref=high(anchorImg);sh=[]
 for j in range(len(A)):
  agree=M[anchor]&M[j]
  if j==anchor or agree.sum()<1800:sh.append([0,0,0]);continue
  w=agree.astype(np.float32);(dx,dy),resp=cv2.phaseCorrelate(ref*w,high(A[j])*w)
  if abs(dx)<=10 and abs(dy)<=10 and resp>.08:
   X=np.array([[1,0,-dx],[0,1,-dy]],np.float32);A[j]=cv2.warpAffine(A[j],X,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT);M[j]=cv2.warpAffine(M[j].astype(np.uint8),X,(W,H),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(bool);weights[j]=cv2.warpAffine(weights[j],X,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);sh.append([float(dx),float(dy),float(resp)])
  else:sh.append([0,0,float(resp)])
 med=np.nanmedian(np.where(M[...,None],A,np.nan),axis=0);diff=np.mean(np.abs(A-med[None]),axis=3);support=M&(diff<21);count=support.sum(0);ok=count>=2
 # require angularly separated source corroboration, not repeated adjacent
 # video viewpoints. Any pair at least 4m apart qualifies.
 separation=np.linalg.norm(C[rows][:,None]-C[rows][None,:],axis=-1);sep=np.zeros_like(ok)
 for a in range(len(rows)):
  for b in range(a+1,len(rows)):
   if separation[a,b]>=4:sep|=support[a]&support[b]
 ok&=sep
 chosen=np.argmax(np.where(support,weights,-1),axis=0);yy0,xx0=np.indices((H,W));rgb=A[chosen,yy0,xx0];anch=support[anchor];rgb[anch]=A[anchor][anch];ok&=np.isfinite(rgb).all(2)
 confidence=cv2.GaussianBlur(ok.astype(np.float32),(0,0),1.0)*ok.astype(np.float32);out=np.dstack([rgb.clip(0,255).astype(np.uint8),np.uint8(confidence*255)]);cv2.imwrite(str(O/f'hotel-lower-dusk-{key}-private.png'),out)
 report[key]={'dimensions':[int(W),int(H)],'trainingRows':rows,'anchorRow':rows[anchor],'smallTrainingAlignmentPx':sh,'corroboratedSeparatedTexels':int(ok.sum()),'targetTexels':int(W*H),'coverage':float(ok.mean()),'reserveRows':q['reserves'].tolist()}
 print('RESULT',key,report[key],flush=True)
(O/'hotel-dusk-lower-bake-public.json').write_text(json.dumps({'limits':'Actual current native training views only, occlusion and two-source consistency plus 4m baseline, residual small alignment. Unsupported transparent; no invented dark foliage texture or held-out color leakage.','faces':report},indent=2))
