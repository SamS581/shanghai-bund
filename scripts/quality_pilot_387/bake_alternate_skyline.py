"""Transfer real calibrated day/night photo appearance onto the identical fixed dusk mesh.
Use training-derived source textures/depth only. Preserve single-source crisp detail and
bounded fallback; no private camera metadata or photos in public report/commits."""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(1);root=Path('release382/Full-scene');out=Path('quality-pilot-387/skyline-anchor');m=json.load(open(root/'scene-manifest.json'));a=json.load(open(out/'anchor-candidates.json'))[0];C=np.asarray(a['cameraWorldM']);R=np.asarray(a['rotationWorldToCamera']);K=np.asarray(a['intrinsicsNormalized']);mesh=np.load(out/'skyline-refined-mesh.npz');pc=(mesh['positions']-C)@R.T;U=np.rint((pc[:,0]/pc[:,2]*K[0]+K[2])*512-.5).astype(int);V=np.rint((pc[:,1]/pc[:,2]*K[1]+K[3])*512-.5).astype(int);D=np.full((512,512),np.inf,'f4');ok=(pc[:,2]>180)&(U>=0)&(U<512)&(V>=0)&(V<512);np.minimum.at(D,(V[ok],U[ok]),pc[ok,2]);valid=np.isfinite(D);dist,idx=distance_transform_edt(~valid,return_indices=True);D=D[tuple(idx)]
N=1536;texture=np.asarray(Image.open(out/'skyline-refined-color.png').resize((N,N),Image.Resampling.LANCZOS));A=texture[:,:,3];rgb0=texture[:,:,:3].astype('f4')/255.;mask=A>127;Y,X=np.mgrid[:N,:N].astype('f4');depth=cv2.resize(D,(N,N),interpolation=cv2.INTER_NEAREST);ray=np.stack([((X+.5)/N-K[2])/K[0],((Y+.5)/N-K[3])/K[1],np.ones_like(X)],-1)@R;P=C+ray*depth[...,None];ys,xs=np.where(mask);P=P[ys,xs]
# Day sources include public and private registered textures. Night uses registered
# corrected actual upper and lower source projections, plus earlier seven views.
day=[(q,m['directDayPhotoSurfaces']['origin'],2400,'direct') for q in m['directDayPhotoSurfaces']['sources']]
D0=m['lightingVariants']['day']['farPhotoDetail'];day += [(q,D0['worldOriginM'],D0['depthEncoding']['maxM'],'encoded') for q in D0['sources']]
N0=m['lightingVariants']['night']['farPhotoDetail'];night=[(q,N0['worldOriginM'],N0['depthEncoding']['maxM'],'encoded') for q in N0['sources']]
for k in ['upperLandmarks','nightFacadeLandmarks']:
 d=m[k].get('projectionByVariant',{}).get('nightCyan')
 if d:night += [(q,d['origin'],d['maxDepthM'],'direct') for q in d['sources']]
reports=[]
for mode,sources in [('day',day),('night',night)]:
 best=np.full(len(P),-1,'f4');B=np.zeros((len(P),3),'f4');agree=np.zeros(len(P),'u1');strong=np.zeros(len(P),'u1')
 for s,O,MD,kind in sources:
  rgb=np.asarray(Image.open(root/s['colorFile']).convert('RGBA'));dep=np.asarray(Image.open(root/s['depthFile']).convert('RGBA'));Q=np.asarray(s['rotationWorldToCamera']);T=np.asarray(s['translationLocal']);k=np.asarray(s['intrinsicsNormalized']);pc=(P-np.asarray(O))@Q.T+T;z=pc[:,2]
  u=pc[:,0]/np.maximum(z,.01)*k[0]+k[2];v=pc[:,1]/np.maximum(z,.01)*k[1]+k[3];good=(z>150)&(z<MD)&(u>.001)&(u<.999)&(v>.001)&(v<.999);idx=np.where(good)[0]
  if not len(idx):continue
  def remap(im,mode=0):return cv2.remap(im,(u[idx]*im.shape[1]-.5).astype('f4').reshape(-1,1),(v[idx]*im.shape[0]-.5).astype('f4').reshape(-1,1),mode,borderMode=cv2.BORDER_CONSTANT)[:,0]
  # OpenCV remap has 32767 dimension limit, split the coordinate array.
  valid=[]
  for j in range(0,len(idx),20000):
   ii=idx[j:j+20000]
   def sample(im,mode):return cv2.remap(im,(u[ii]*im.shape[1]-.5).astype('f4').reshape(-1,1),(v[ii]*im.shape[0]-.5).astype('f4').reshape(-1,1),mode,borderMode=cv2.BORDER_CONSTANT)[:,0]
   c=sample(rgb,cv2.INTER_LINEAR);d=sample(dep,cv2.INTER_NEAREST);z0=(d[:,0].astype('f4')*256+d[:,1].astype('f4'))*MD/65535.;er=np.abs(z0-z[ii]);tol=np.maximum(12,z[ii]*.055);good2=(c[:,3]>225)&(d[:,3]>200)&(er<tol)
   jj=ii[good2];cc=c[good2,:3].astype('f4')/255.;rel=er[good2]/tol[good2];score=1-rel*.82;score*=1/(1+np.linalg.norm(np.asarray(s['cameraWorldM'])-C)/600.)
   if kind=='direct':score*=1-np.clip(d[good2,2]/35.,0,.45)
   agree[jj]+=1;strong[jj]+=(rel<.42).astype('u1')
   improve=score>best[jj];best[jj[improve]]=score[improve];B[jj[improve]]=cc[improve]
   valid.append(len(jj))
  # never emit private source details
 # Source depth agreement gates actual pixels. Remaining sky material is explicitly
 # inferred using a simple alternate-mode color and not called observed.
 qualified=(best>.18)&((agree>=2)|(strong>=1));base=rgb0[ys,xs]
 if mode=='day':
  lum=base.mean(1,keepdims=True);fallback=np.clip((base*.65+lum*.35)*1.02+.06,0,1)
 else:
  lum=base.mean(1,keepdims=True);bright=np.clip((lum-.42)*1.7,0,1);warm=np.clip((base[:,0:1]-base[:,2:3])*2,0,1);fallback=base*.17+base*bright*(.35+.22*warm)
 final=fallback.copy();final[qualified]=B[qualified]
 textureOut=np.zeros_like(texture);textureOut[:,:,3]=A;textureOut[ys,xs,:3]=np.uint8(np.clip(final*255+.5,0,255))
 Image.fromarray(textureOut).save(out/f'skyline-{mode}-private.png',compress_level=5)
 reports.append({'mode':mode,'eligiblePixels':len(P),'observedColorPixels':int(qualified.sum()),'coverage':float(qualified.mean()),'multiSourcePixels':int((qualified&(agree>=2)).sum()),'sourcePhotos':len(sources),'fallbackPixels':int((~qualified).sum()),'limits':'Actual calibrated source colors gated against fixed depth; unobserved appearance inferred. Includes private owner-photo derivatives, not public.'})
 print(reports[-1],flush=True)
(out/'alternate-private-report.json').write_text(json.dumps({'results':reports,'private':True},indent=2))
