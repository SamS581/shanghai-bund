"""Fixed upper hotel crown texture from actual original panorama color
samples on connected source-constrained inset wall planes. Corroborated
multi-source color only; transparency elsewhere. No protected audio."""
import json,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(2);J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=Q['C'],Q['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));report={}
for f in sorted(O.glob('hotel-crown-*-visibility-private.npz')):
 q=np.load(f);key=f.name.split('hotel-crown-')[1].split('-visibility')[0];v=q['vertices'];N=q['normal'];W,H=q['targetSize'];x,y=np.meshgrid((np.arange(W)+.5)/W,1-(np.arange(H)+.5)/H);P=(1-x)[...,None]*(1-y)[...,None]*v[0]+x[...,None]*(1-y)[...,None]*v[1]+x[...,None]*y[...,None]*v[2]+(1-x)[...,None]*y[...,None]*v[3]
 rgb=[];weights=[];vis=[];rows=[]
 for j,i in enumerate(q['train']):
  im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[int(i)]['id']}.jpg"));d=P-C[i];dist=np.linalg.norm(d,axis=2);d/=dist[...,None];loc=d@R[i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));u=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);y0=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);a=cv2.remap(im,u,y0,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  m=cv2.resize(q['masks'][j],(W,H),interpolation=cv2.INTER_NEAREST);m=cv2.erode(m,np.ones((5,5),np.uint8)).astype(bool);B,G,R0=np.moveaxis(a.astype(float),2,0);L=.0722*B+.7152*G+.2126*R0;m&=~((B>R0+28)&(L>145));m&=L>3
  rgb.append(a);vis.append(m);weights.append(np.clip(-(d@N),0,1)**2/np.maximum(dist,1)**2);rows.append(int(i))
 A=np.array(rgb,np.float32);M=np.array(vis,bool);weights=np.array(weights,np.float32);score=[np.sum(w*m)for w,m in zip(weights,M)];anchor=int(np.argmax(score));med=np.nanmedian(np.where(M[...,None],A,np.nan),axis=0);diff=np.mean(abs(A-med[None]),axis=3);ok0=M&(diff<27);ok=ok0.sum(0)>=2;choose=np.argmax(np.where(ok0,weights,-1),axis=0);yy,xx=np.indices((H,W));color=A[choose,yy,xx];use=ok0[anchor];color[use]=A[anchor][use]
 alpha=np.uint8(np.clip(cv2.GaussianBlur(ok.astype(np.float32),(0,0),.7)*ok*255,0,255));out=np.dstack([np.uint8(np.clip(color,0,255)),alpha]);cv2.imwrite(str(O/f'hotel-crown-{key}-native-private.png'),out)
 report[key]={'targetSize':[int(W),int(H)],'anchorTrainingRow':rows[anchor],'corroboratedColorTexels':int(ok.sum()),'coverage':float(ok.mean()),'perSourceVisibleCounts':M.sum((1,2)).tolist()}
 print(key,report[key])
(O/'hotel-crown-native-bake-public.json').write_text(json.dumps({'limits':'Source-supported multi-view color on physically located estimated inset crown faces; alpha unobserved. Single coherent source where supported, no reserve photo fit.','faces':report},indent=2))
