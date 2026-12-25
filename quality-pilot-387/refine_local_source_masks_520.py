"""Refine the real training silhouettes and suppress observed near lamps.
The marked exclusions are source-image lamp regions, not held-out pixels.
No new photographic color is produced. Mesh support expands only as an
inferred proxy so the second source can fill source occlusions."""
import json,numpy as np,cv2
from PIL import Image
from pathlib import Path
cv2.setNumThreads(2)
p=Path('quality-pilot-387/skyline-local-519');m=json.load(open(p/'manifest-private.json'))
# x coordinates at 512-pixel-wide training contact sheet, source-specific.
lamps={'1017706827464308':[54,443],'1026575037180615':[411],'1106131022465158':[294],'1141324432072120':[154,506],'1180507424337624':[393],'1465867939032468':[82,362],'1665497524834223':[4,422],'2232857470970513':[188,206],'2618393215330106':[268],'29244832708542812':[53],'3338907653165090':[307],'4880907875478379':[18,500]}
rows=[]
for k,q in m['sources'].items():
 A=np.array(Image.open(p/(k+'-rgba.png')).convert('RGBA'));H,W=A.shape[:2];Y,X=np.mgrid[:H,:W];alpha=A[...,3]>127;rgb=A[...,:3].astype('f4');x=(X/W-.5).astype('f4');y=(Y/H-.5).astype('f4')
 # Learn smooth local dusk sky, using only genuinely unoccupied upper pixels.
 sel=(Y<.62*H)&(~cv2.dilate(alpha.astype('u1'),np.ones((17,17),'u1')).astype(bool))&(Y%6==0)&(X%6==0)
 def phi(x,y):return np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1)
 B=phi(x[sel],y[sel]);c=rgb[sel];keep=np.ones(len(c),bool)
 for _ in range(3):
  w=np.linalg.lstsq(B[keep],c[keep],rcond=None)[0];e=np.linalg.norm(B@w-c,axis=1);keep=e<np.percentile(e,85)
 sky=phi(x,y)@w;diff=np.mean(abs(rgb-sky),axis=-1);near=cv2.dilate(alpha.astype('u1'),np.ones((13,13),'u1'))>0
 # Native edge refinement: reject sky-like wedges and retain strong near
 # edges; near waterline appearance does not follow a sky polynomial.
 a0=alpha.copy();a0[Y<.75*H]&=diff[Y<.75*H]>7
 a0 |= near&(diff>22)&(Y<.75*H)
 # Explicit mask of lamp shade/pole/glow regions in training image only.
 occ=np.zeros((H,W),'u1')
 for x0 in lamps.get(k,[]):
  cv2.ellipse(occ,(int(x0*4),755),(65,100),0,0,360,255,-1)
 a0&=occ==0
 # Existing alpha has holes where people/poles occluded buildings; preserve
 # those gaps rather than invent colors. The bracket second source can fill.
 A[...,3]=cv2.GaussianBlur(np.uint8(a0)*255,(3,3),.55)
 Image.fromarray(A).save(p/(k+'-refined-rgba.png'));Image.fromarray(occ).save(p/(k+'-occ.png'))
 # Confidence in actual unobstructed sky; low building holes remain unknown.
 skyKnown=(diff<7)&(Y<.75*H)&(~a0)&(occ==0)
 Image.fromarray(np.uint8(skyKnown)*255).save(p/(k+'-sky-known.png'))
 # Rectangular support across entire skyline angular extent, same existing
 # smooth depth grid; no added measured color or depth.
 D=np.load(p/(k+'-mesh-private.npz'));V=D['positions'];uv=D['uv'];nU=len(np.unique(uv[:,0]));nV=len(V)//nU;assert nU*nV==len(V);g=np.arange(len(V)).reshape(nV,nU);T=np.concatenate([np.stack([g[:-1,:-1],g[1:,:-1],g[:-1,1:]],-1).reshape(-1,3),np.stack([g[1:,:-1],g[1:,1:],g[:-1,1:]],-1).reshape(-1,3)]);np.savez_compressed(p/(k+'-proxy-private.npz'),positions=V,uv=uv,triangles=T.astype('i4'))
 rows.append({'source':k,'oldAlphaPixels':int(alpha.sum()),'refinedAlphaPixels':int(a0.sum()),'excludeLampPositions':len(lamps.get(k,[])),'proxyTriangles':len(T)})
(p/'mask-refinement-report.json').write_text(json.dumps({'sources':rows,'limits':'Training-only sky polynomial and manually marked near lamp zones. Missing/occluded source pixels remain transparent; no inferred color.'},indent=2));print('refined',len(rows),'sources')
