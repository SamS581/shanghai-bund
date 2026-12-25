"""Rectify a real pier front across three full-resolution training panoramas.
Actual pixels only. Use robust agreement and no reconstruction of unseen sides.
The source geometry and photos stay private."""
import json,numpy as np,cv2
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/rail-crops-490');a=json.load(open(p/'pier-fit-private.json'));pts=np.array(a['cornersWorldM']);poses=json.load(open('capture/poses.json'))['poses'];names=[86.43,90.46,95.45]
W,H=512,320;u=(np.arange(W)+.5)/W;v=(np.arange(H)+.5)/H;U,V=np.meshgrid(u,v)
tl,tr,bl,br=pts[:4];P=(1-V[...,None])*((1-U[...,None])*tl+U[...,None]*tr)+V[...,None]*((1-U[...,None])*bl+U[...,None]*br)
ims=[];weights=[];src=[]
for x in names:
 q=min([q for q in poses if q['role']=='train'],key=lambda q:abs(q['cameraLocalM'][2]-x));C=np.array(q['cameraLocalM']);R=np.asarray(q['rotationCameraToWorld']);I=np.array(Image.open(Path('full-originals')/(q['id']+'.jpg')).convert('RGB'));r=(P-C)@R;N=np.linalg.norm(r,axis=-1);s=((np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*I.shape[1]/(2*np.pi)-.5).astype('f4');t=((.5-np.arcsin(np.clip(r[...,1]/N,-1,1))/np.pi)*I.shape[0]-.5).astype('f4');J=cv2.remap(I,s,t,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);ims.append(J.astype('f4'));weights.append(1/np.linalg.norm(C-P.mean((0,1)))**2);src.append(q['id']);Image.fromarray(J).save(p/f'pier-front-{x:.2f}.png')
A=np.stack(ims);med=np.median(A,axis=0);good=np.abs(A-med).mean(-1)<24;w=np.array(weights)[:,None,None]*good;fused=np.sum(A*w[...,None],0)/np.maximum(w.sum(0)[...,None],1e-9)
fused=np.where((w.sum(0)>0)[...,None],fused,med)
# Keep the measured central stone pattern; light normalization removes the
# photograph's average illumination level, not the physical seams.
rgb=np.uint8(np.clip(fused+.5,0,255));Image.fromarray(rgb).save(p/'pier-front-consensus.png')
r={'trainingSources':src,'dimensions':[W,H],'agreement2Plus':float((good.sum(0)>=2).mean()),'sourceMeanRGB':rgb.mean((0,1)).tolist(),'limits':'Actual pixels projected from three photographs. Some sharp marks remain; not a measured material BRDF and no unseen side texture.'}
(p/'pier-texture-report.json').write_text(json.dumps(r,indent=2));print(r)
