"""Training-only cross-view upper silhouette width fit. Use full-resolution
source RGB with robust local sky estimation, not coarse semantic boundary.
Calibrated roof axes remain fixed; only cross-sectional width changes.
Jin Mao remains conservative because of foreground/neighbor occlusion."""
import json,ctypes,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from landmark_depth_proxies import mesh
cv2.setNumThreads(1);P,F=mesh();axes=np.array([[1446.49533333,462.26766667],[1607.05285714,347.28857143],[1453.86185185,271.00222222]])
dist=np.linalg.norm(P[:,None,[0,2]]-axes[None,:,:],axis=2);groups=np.argmin(dist,axis=1);use=dist.min(1)<110
m=json.load(open('three-towers-320/triangulated.json'));records=json.load(open('three-towers-320/crop-records.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
lib=ctypes.CDLL('/tmp/raster_landmark_312.so');lib.render_color.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
out=Path('three-tower-width-323');out.mkdir(exist_ok=True)
def project(P,r,q):
 W,H=r['size'];C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld']);v=(P-C)@Q;depth=np.linalg.norm(v,axis=1);u=(np.arctan2(v[:,0],-v[:,2])%(2*np.pi))*W/(2*np.pi)-.5;y=(.5-np.arcsin(np.clip(v[:,1]/depth,-1,1))/np.pi)*H-.5;cx=(r['crop'][0]+r['crop'][2])/2;u=(u-cx+W/2)%W-W/2+cx;return np.ascontiguousarray(np.column_stack([u-r['crop'][0],y-r['crop'][1],depth]),'f4')
def mask_for(V,F,r,q,shape):
 pr=project(V,r,q);h,w=shape;z=np.full((h,w),np.inf,'f4');C=np.zeros((h,w,3),'f4');rgb=np.ones_like(V,'f4');ff=np.ascontiguousarray(F,'u4');lib.render_color(pr.ctypes.data,rgb.ctypes.data,ff.ctypes.data,len(ff),w,h,z.ctypes.data,C.ctypes.data)
 return np.isfinite(z)
def actual_edges(I,mask,ylo,yhi):
 # A row is eligible only where both bracketing sky bands have similar
 # smooth colors. Small disconnected detail around the aperture isn't
 # treated as the exterior boundary.
 h,w=mask.shape;rows=[]
 for y in range(max(0,ylo),min(h,yhi),2):
  xx=np.where(mask[y])[0]
  if len(xx)<7:continue
  l,r=int(xx.min()),int(xx.max())
  a=max(0,l-34);b=min(w,r+35);L=I[y,max(a,l-30):max(a,l-15)];R=I[y,min(b,r+15):min(b,r+30)]
  if len(L)<6 or len(R)<6:continue
  sl=np.median(L,axis=0);sr=np.median(R,axis=0)
  if np.linalg.norm(sl-sr)>15 or np.median(np.linalg.norm(L-sl,axis=1))>9 or np.median(np.linalg.norm(R-sr,axis=1))>9:continue
  sky=np.linspace(sl,sr,b-a);d=np.linalg.norm(I[y,a:b]-sky,axis=1);iv=np.where(d>22)[0]+a
  iv=iv[(iv>l-17)&(iv<r+18)]
  if len(iv)<6:continue
  ll,rr=int(iv.min()),int(iv.max())
  if ll<=l-16 or rr>=r+17 or rr-ll<5:continue
  rows.append((y,ll,rr))
 return np.array(rows,dtype=int).reshape(-1,3)
report=[];sheet=Image.new('RGB',(1140,720),'#242424');D=ImageDraw.Draw(sheet)
for i,(key,H) in enumerate([('ShanghaiRoof',632),('SWFCroof',492),('JinMaoTip',420.5)]):
 target=np.array(m[key]['worldM']);sel=use&(groups==i);V=P.copy();V[np.ix_(sel,[0,2])]+=target[[0,2]]-axes[i];V[sel,1]*=target[1]/H;tr=F[sel[F].all(1)]
 samples=[]
 for j,r in enumerate(records):
  q=poses[r['photoId']];assert q['role']=='train';I=np.asarray(Image.open(f'three-towers-320/train-{j}.jpg').convert('RGB'),dtype=np.float32);ma=mask_for(V,tr,r,q,I.shape[:2])
  # Upper clear silhouette only; later lower volumes are occluded.
  if i==0:ylo,yhi=52,265
  elif i==1:ylo,yhi=(175+j*5,204+j*5)
  else:
   if j<4:continue
   ylo,yhi=(227 if j==4 else 232,265 if j==4 else 275)
  obs=actual_edges(I,ma,ylo,yhi)
  if len(obs)>=5:samples.append((j,r,q,I,obs,ma))
 def objective(scale):
  X=V.copy();X[np.ix_(sel,[0,2])]=target[[0,2]]+(V[np.ix_(sel,[0,2])]-target[[0,2]])*scale;errors=[]
  for j,r,q,I,obs,ma in samples:
   pred=mask_for(X,tr,r,q,I.shape[:2]);e=[]
   for y,l,rr in obs:
    ix=np.where(pred[y])[0]
    if len(ix):e.extend([abs(ix.min()-l),abs(ix.max()-rr)])
   errors.extend(e)
  return float(np.median(errors)) if errors else float('inf')
 if i<2 and len(samples)>=3:
  # Prevent ill-conditioned width estimates from exceeding plausible cross-sections.
  scales=np.linspace(.72,1.12,21);err=[objective(s) for s in scales];best=float(scales[int(np.argmin(err))]);base=objective(1.);after=objective(best)
 else:best=1.;base=objective(1.);after=base
 X=V.copy();X[np.ix_(sel,[0,2])]=target[[0,2]]+(V[np.ix_(sel,[0,2])]-target[[0,2]])*best
 report.append({'tower':key,'scale':best,'trainViews':len(samples),'trainingRows':int(sum(len(v[4]) for v in samples)),'medianEdgeErrorPxBefore':base if np.isfinite(base) else None,'medianEdgeErrorPxAfter':after if np.isfinite(after) else None,'limits':'Upper silhouette inferred from sky-bracketed actual training color. Roof axis fixed; Jin Mao scale not optimized due occlusion.'})
 if samples:
  for k,choice in enumerate([samples[0],samples[-1]]):
   j,r,q,I,obs,old=choice;img=I.astype('u1').copy();new=mask_for(X,tr,r,q,I.shape[:2]);oldc,_=cv2.findContours(old.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);newc,_=cv2.findContours(new.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(img,oldc,-1,(255,65,65),1);cv2.drawContours(img,newc,-1,(75,255,75),1)
   for y,l,rr in obs:cv2.circle(img,(l,y),1,(0,150,255),-1);cv2.circle(img,(rr,y),1,(0,150,255),-1)
   xx,yy=np.where(old.T);x0=max(0,int(xx.min())-20);x1=min(img.shape[1],int(xx.max())+20);y0=max(0,int(yy.min())-10);y1=min(img.shape[0],int(yy.max())+10)
   tile=Image.fromarray(img[y0:y1,x0:x1]);tile.thumbnail((178,640));x=i*380+k*190;sheet.paste(tile,(x+(190-tile.width)//2,48));D.text((x+3,7),f'{key} train {j}',fill='white');D.text((x+3,24),f'scale {best:.2f}',fill='white')
(out/'report.json').write_text(json.dumps(report,indent=2));sheet.save(out/'training-width-fit.jpg',quality=91);print(json.dumps(report,indent=2))
