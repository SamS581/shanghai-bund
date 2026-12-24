"""High-resolution silhouette separation using smooth sky colour model and observed
city foreground. Replace close lamp obstruction only by an alternate frozen TRAIN view.
Prior depth variation remains, never use the held-out panorama."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(2)
out=Path('quality-pilot-387/skyline-anchor');root=Path('release382/Full-scene');man=json.load(open(root/'scene-manifest.json'));meta=man['eastPhotoSurfaces'];data={p['id']:p for p in json.load(open('capture/poses.json'))['poses']}
S=2048;Y,X=np.mgrid[:S,:S].astype('f4');sources=json.load(open(out/'anchor-candidates.json'));source=sources[0];alt=sources[4]
def project(q):
 R=np.asarray(q['rotationWorldToCamera']);K=np.asarray(q['intrinsicsNormalized']);C=np.asarray(q['cameraWorldM']);pose=data[q['id']];assert pose['role']=='train';rays=np.stack([((X+.5)/S-K[2])/K[0],((Y+.5)/S-K[3])/K[1],np.ones_like(X)],-1)@R;ray=rays@np.asarray(pose['rotationCameraToWorld'])
 def pano(a,W,H,mode):
  nn=np.linalg.norm(ray,axis=-1);u=((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*W/(2*np.pi)-.5).astype('f4');v=((.5-np.arcsin(np.clip(ray[...,1]/nn,-1,1))/np.pi)*H-.5).astype('f4');return cv2.remap(a,u,v,mode,borderMode=cv2.BORDER_WRAP)
 I=np.asarray(Image.open('full-originals/'+q['id']+'.jpg').convert('RGB'));L=np.asarray(Image.open('capture/train/'+q['id']+'-labels.png'));rgb=pano(I,*I.shape[1::-1],cv2.INTER_CUBIC);lab=pano(L,*L.shape[1::-1],cv2.INTER_NEAREST)
 return rgb,lab,rays
def sky_separator(rgb,lab,baselines,remove_rect=None):
 n=1024;a=cv2.resize(rgb,(n,n),interpolation=cv2.INTER_AREA).astype('f4');b=cv2.resize(lab,(n,n),interpolation=cv2.INTER_NEAREST);yy,xx=np.mgrid[:n,:n].astype('f4');x=(xx+.5)/n*2-1;y=(yy+.5)/n*2-1
 # Row-dependent sky fit from actual labelled sky pixels at the same elevation.
 # This captures the non-polynomial dusk pink horizon and avoids extrapolated
 # sky colour causing broad polygonal halos around distant buildings.
 known=(b==10)&(yy<n*.59)&(yy>n*.05)
 known=cv2.erode(known.astype('u1'),np.ones((5,5),'u1'))>0
 coeff=np.full((n,2,3),np.nan,'f4')
 for j in range(n):
  ji,jx=np.where(known[max(0,j-3):min(n,j+4)])
  if len(jx)<35:continue
  jy=ji+max(0,j-3);F=np.stack([np.ones(len(jx)),x[jy,jx]],-1);C=a[jy,jx];good=np.ones(len(C),bool)
  for _ in range(3):
   q=np.linalg.lstsq(F[good],C[good],rcond=None)[0];e=np.max(abs(F@q-C),axis=1);good=e<max(4,np.percentile(e,88))
   if good.sum()<15:break
  coeff[j]=q
 for i in range(2):
  for c in range(3):
   v=coeff[:,i,c];k=np.isfinite(v)
   v[:]=np.interp(np.arange(n),np.where(k)[0],v[k])
   v[:]=cv2.GaussianBlur(v[:,None],(1,11),0).ravel()
 sky=coeff[:,0,None,:]+coeff[:,1,None,:]*x[...,None];err=np.max(abs(a-sky),axis=-1)
 base=np.interp(xx[0]/n*768,[v[0] for v in baselines],[v[1] for v in baselines])[None,:]/768*n
 candidate=(yy<=base)&(yy>n*.17)
 # Smooth source sky has very small residual. Retain high contrast thin tower
 # parts and internal facade areas whose semantic mask supports the structure.
 sem=np.isin(b,[2,3,4,5,6,7,8,9]);solid=cv2.erode(sem.astype('u1'),np.ones((5,5),'u1'))>0
 raw=candidate&((err>21)|((err>14)&solid))
 if remove_rect:
  x0,y0,x1,y1=remove_rect;raw[(xx>=x0/768*n)&(xx<=x1/768*n)&(yy>=y0/768*n)&(yy<=y1/768*n)]=False
 raw=cv2.morphologyEx(raw.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1'))>0
 # Keep only components touching a horizontal band just above the far bank,
 # plus the Pearl antenna which has actual continuous supported geometry.
 num,labels,stats,_=cv2.connectedComponentsWithStats(raw.astype('u1'),8);keep=np.zeros(num,bool)
 bottom=(yy>=base-85)&(yy<=base);keep[np.unique(labels[bottom&raw])]=True
 keep&=stats[:,cv2.CC_STAT_AREA]>=15;keep[0]=False;ok=keep[labels]
 # Fill only sub-pixel internal pinholes; preserve large real sky windows/openings.
 ok=cv2.morphologyEx(ok.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1'))>0
 return cv2.resize(ok.astype('u1')*255,(S,S),interpolation=cv2.INTER_LINEAR),sky,err
rgb,lab,rays=project(source);ar,al,arays=project(alt)
alpha,_,_=sky_separator(rgb,lab,[(0,459),(100,457),(250,455),(400,453),(550,451),(768,450)],(628,406,675,464))
aa,_,_=sky_separator(ar,al,[(0,456),(150,455),(350,454),(550,452),(768,451)],(495,406,540,467))
# Use existing anchor depth prior fused mesh to fill the region blocked by the foreground lamp.
# Recreate depth grid with known source camera and nearest-supported old depth.
D=np.zeros((512,512),'f4');q=source;K=np.asarray(q['intrinsicsNormalized']);R=np.asarray(q['rotationWorldToCamera']);C=np.asarray(q['cameraWorldM'])
old=np.load(out/'skyline-fixed-world-mesh.npz');pc=(old['positions']-C)@R.T;u=np.rint((pc[:,0]/pc[:,2]*K[0]+K[2])*512-.5).astype(int);v=np.rint((pc[:,1]/pc[:,2]*K[1]+K[3])*512-.5).astype(int);good=(pc[:,2]>180)&(u>=0)&(u<512)&(v>=0)&(v<512)
D0=np.full((512,512),np.inf,'f4');np.minimum.at(D0,(v[good],u[good]),pc[good,2]);D0[~np.isfinite(D0)]=0
support=D0>180
dist,idx=distance_transform_edt(~support,return_indices=True);near=D0[tuple(idx)];D=near.astype('f4')
# Reproject every physical world point in occluded strip to alternate actual source.
dep=cv2.resize(D,(S,S),interpolation=cv2.INTER_NEAREST);P=C+rays*dep[...,None];AR=np.asarray(alt['rotationWorldToCamera']);AC=np.asarray(alt['cameraWorldM']);AK=np.asarray(alt['intrinsicsNormalized']);ap=(P-AC)@AR.T
u=((ap[...,0]/np.maximum(ap[...,2],1)*AK[0]+AK[2])*S-.5).astype('f4');v=((ap[...,1]/np.maximum(ap[...,2],1)*AK[1]+AK[3])*S-.5).astype('f4')
patch=(X>=628/768*S)&(X<=675/768*S)&(Y>=403/768*S)&(Y<=458/768*S)
altAlpha=cv2.remap(aa,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);altRGB=cv2.remap(ar,u,v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT);use=patch&(altAlpha>127)
rgb[patch]=altRGB[patch];alpha[patch]=altAlpha[patch]
# Build depth-varying surface covering new complete source silhouette, with nearest
# old support explicitly a completion, not newly measured.
alphaLo=cv2.resize(alpha,(512,512),interpolation=cv2.INTER_AREA)>0;keep=cv2.dilate(alphaLo.astype('u1'),np.ones((3,3),'u1'))>0;D=np.where(keep,D,0)
med=cv2.medianBlur(D,5);same=(med>0)&(D>0)&(abs(med-D)<np.maximum(15,D*.025));D[same]=med[same]
yy,xx=np.mgrid[:512,:512].astype('f4');grid=np.stack([((xx+.5)/512-K[2])/K[0],((yy+.5)/512-K[3])/K[1],np.ones_like(xx)],-1)@R;P=C+grid*D[...,None];ids=np.arange(512*512).reshape(512,512);F=np.concatenate((np.stack([ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]],-1).reshape(-1,3),np.stack([ids[:-1,1:],ids[1:,:-1],ids[1:,1:]],-1).reshape(-1,3)));vals=D.ravel()[F]
# Small depth jumps are plausible neighboring facades. Keep only bounded
# jumps, never bridge enormous erroneous depth discontinuities.
F=F[(vals.min(1)>180)&((vals.max(1)-vals.min(1))<np.maximum(75,vals.mean(1)*.20))]
used=np.unique(F);lut=np.full(512*512,-1,'i4');lut[used]=np.arange(len(used));uv=np.stack([(xx+.5)/512,1-(yy+.5)/512],-1).reshape(-1,2)[used]
np.savez_compressed(out/'skyline-refined-mesh.npz',positions=P.reshape(-1,3)[used].astype('f4'),triangles=lut[F].astype('i4'),uv=uv.astype('f4'))
Image.fromarray(np.dstack([rgb,alpha])).save(out/'skyline-refined-color.png',compress_level=5)
report={'sourceId':source['id'],'replacementSourceId':alt['id'],'source':'Mapillary / andreymaznyak CC BY-SA 4.0, frozen train roles','opaquePixels':int((alpha>127).sum()),'alternateFillPixels':int(use.sum()),'geometryVertices':len(used),'geometryTriangles':len(F),'depthSupportPixels':int((support&alphaLo).sum()),'completedDepthPixels':int((~support&alphaLo).sum()),'limits':'Near lamp mask and skyline horizon set from training photos. Actual alternate image fills obstruction in world depth; completed depths are inferred. No heldout image used.'};(out/'refined-report.json').write_text(json.dumps(report,indent=2));print(report)
