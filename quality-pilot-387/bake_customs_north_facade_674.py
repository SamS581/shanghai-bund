"""Native north wall texture on calibrated side plane. Use one clear sharp
source for texture; independent corroboration counted at low-frequency
agreement. Source masks exclude neighboring grey building, trees and lamps;
unobserved lower/roof geometry is not claimed as measured."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
p=Path('quality-pilot-387/customs-side-672');d=p.parent/'customs-front-661';m=json.load(open(d/'main-facade-663-report-private.json'));r=json.load(open(p/'north-side-axes-673-private.json'));b=json.load(open(d/'main-body-corners-671-private.json'));C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};P0=np.array(r['windowWorldM']);eco=np.array(r['windowEOffsetsM']);obs={int(k):v for k,v in r['observations'].items()}
# Broad body reference coordinate from rear to front. Keep actual stone band
# and the measured opening heights. The narrow outer cornice is not baked here.
e0,e1=r['rearEMedian'],b['cornerPlaneOffsetM'];y0,y1=b['heightRangeM'];W,H=840,480;xx,yy=np.meshgrid(np.linspace(e0,e1,W,endpoint=False)+(e1-e0)/W*.5,np.linspace(y1,y0,H,endpoint=False)-(y1-y0)/H*.5)
# Measured glass plane and exterior masonry plane differ. For the atlas
# frame use measured side plane (stable actual axes) and direct regional
# projection; separate physical relief will use the same metric UVs.
XZ=C+N*r['normalAlongN_M']+E*xx[...,None];P=np.stack([XZ[...,0],yy,XZ[...,1]],-1)
polys={
-10:[[(749,625),(832,642),(842,758),(748,758)]],
5:[[(764,617),(865,636),(872,767),(764,766)]],
25:[[(793,602),(936,631),(939,774),(794,769)]],
45:[[(835,592),(947,635),(947,785),(835,777)]]}
def project(X,k):
 q=M[k];cam=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);K=q['intrinsicsNormalized'];v=(X-cam)@R.T;return (v[...,:2]/v[...,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
rgb=[];masklist=[];support=[]
for k,pol in polys.items():
 im=np.asarray(Image.open(p/f'view-{k}.jpg').convert('RGB'),dtype='f4')/255;mask=np.zeros(im.shape[:2],'u1');cv2.fillPoly(mask,[np.array(pol,'i4')],255)
 Q=project(P,k);pred=project(P0,k);res=np.full((5,2,2),np.nan)
 for i,v in enumerate(obs[k]):
  for j,u in enumerate(v):
   if u is not None:res[i,j]=np.asarray(u)-pred[i,j]
 corr=[]
 for j in [0,1]:
  good=np.isfinite(res[:,j,0]);order=np.argsort(eco[good]);coords=eco[good][order];v=res[good,j][order];corr.append(np.stack([np.interp(xx,coords,v[:,h]) for h in [0,1]],-1))
 f=np.clip((yy-r['bottomY'])/(r['topY']-r['bottomY']),0,1)[...,None];Q+=np.clip(f*corr[0]+(1-f)*corr[1],-8,8);u,v=Q[...,0].astype('f4'),Q[...,1].astype('f4');A=cv2.remap(im,u,v,cv2.INTER_CUBIC);ok=cv2.remap(mask,u,v,cv2.INTER_NEAREST)>0;rgb.append(A);masklist.append(ok);support.append({'camera':k,'visibleTexels':int(ok.sum())})
A=np.stack(rgb);V=np.stack(masklist);low=np.stack([cv2.GaussianBlur(q,(0,0),2.3) for q in A]);primary=list(polys).index(45);secondary=list(polys).index(25)
# Camera 45 has the strongest actual native detail of all five strips. Use
# camera 25 only where 45's clear side mask does not cover; no local switching.
confirmed=V[primary]&((V[secondary]&(np.mean(abs(low[primary]-low[secondary]),axis=-1)<.20)) | (V[1]&(np.mean(abs(low[primary]-low[1]),axis=-1)<.20)))
alt=(~V[primary])&V[secondary];prim=V[primary];out=np.where(prim[...,None],A[primary],A[secondary]);available=prim|alt;alpha=np.clip(cv2.distanceTransform(available.astype('u1'),cv2.DIST_L2,3)/4,0,1)
Image.fromarray((np.clip(np.concatenate([out,alpha[...,None]],-1),0,1)*255).astype('u1'),'RGBA').save(p/'north-facade-674-rgba.png')
rep={'eastRangeM':[e0,e1],'heightRangeM':[y0,y1],'sourcePlaneAlongN_M':r['normalAlongN_M'],'resolution':[W,H],'corroboratedTexels':int(confirmed.sum()),'corroboratedAreaM2':float(confirmed.mean()*(e1-e0)*(y1-y0)),'actualSourceTexels':int(available.sum()),'actualTextureCoverage':float(available.mean()),'sources':support,'primaryCamera':45,'fallbackCamera':25,'limits':'Actual single-source native radiance on measured side plane with independently counted regional corroboration. Outer masonry relief and unobserved roof/base fallback are not measured.'}
(p/'north-facade-674-report-private.json').write_text(json.dumps(rep,indent=2));print(rep)
