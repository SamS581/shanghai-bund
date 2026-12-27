"""Native day/night color on exact selected physical Shanghai Tower and SWFC
geometry. Use training source photos only, local roof-anchor lookup
registration; actual mode colors never derived from dusk. Source alpha,
conservative sky and foreground bounds and view facing. Geometry unchanged."""
import cv2,numpy as np,json
from pathlib import Path
from scipy.ndimage import distance_transform_edt
O=Path('quality-pilot-387/journey-expansion-1493/signal-east-multiview-1958');cams=json.load(open(O/'east-mode-corrected-cameras-private.json'));align=json.load(open(O/'east-two-tower-mode-local-texture-registration-private.json'));warp=json.load(open(O/'east-two-tower-mode-silhouette-warp-private.json'));cv2.setNumThreads(2)
def raster_swfc():
 D=np.load(O/'east-swfc-refined-geometry-private.npz');P=D['points'];T=D['uv'];F=D['faces'];M=D['materials'];W,H=1536,1024;world=np.zeros((H,W,3),np.float32);norm=np.zeros_like(world);valid=np.zeros((H,W),bool)
 for q,m in zip(F,M):
  if m!=0:continue
  for tri in [q[[0,1,2]],q[[0,2,3]]]:
   a,b,c=T[tri]*[W,H]-.5;lo=np.maximum(np.floor(np.min([a,b,c],axis=0)).astype(int),0);hi=np.minimum(np.ceil(np.max([a,b,c],axis=0)).astype(int),[W-1,H-1])
   if np.any(hi<lo):continue
   x,y=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1));den=np.cross(b-a,c-a)
   if abs(den)<1e-7:continue
   p=np.stack([x,y],axis=-1)-a;w1=np.cross(p,c-a)/den;w2=np.cross(b-a,p)/den;w0=1-w1-w2;mask=(w0>=-.001)&(w1>=-.001)&(w2>=-.001)
   if not mask.any():continue
   ix=x[mask];iy=y[mask];world[iy,ix]=P[tri[0]][None]*w0[mask,None]+P[tri[1]][None]*w1[mask,None]+P[tri[2]][None]*w2[mask,None]
   v=np.cross(P[tri[1]]-P[tri[0]],P[tri[2]]-P[tri[0]]);v/=max(np.linalg.norm(v),1e-9)
   center=np.mean(P[tri],axis=0);ifout=np.dot(v[[0,2]],center[[0,2]]-[1684.7,347.8])>0
   if not ifout:v=-v
   norm[iy,ix]=v;valid[iy,ix]=True
 return world,norm,valid
def raster_tower():
 D=np.load(O/'east-shanghai-tower-refined-geometry-private.npz');P=cv2.resize(D['points'].astype(np.float32),(1024,1024),interpolation=cv2.INTER_LINEAR);dpdu=np.gradient(P,axis=1);dpdv=np.gradient(P,axis=0);N=np.cross(dpdv,dpdu);N/=np.maximum(np.linalg.norm(N,axis=2,keepdims=True),1e-8);flip=np.sum(N[...,[0,2]]*(P[...,[0,2]]-[1441.44,470.43]),axis=2)<0;N[flip]*=-1
 return P,N,np.ones(P.shape[:2],bool)
def sample(im,x,y,mode=cv2.INTER_LINEAR):
 return np.concatenate([cv2.remap(im,x[j:j+22000,None],y[j:j+22000,None],mode)[:,0]for j in range(0,len(x),22000)],axis=0)
report=[]
for landmark,fn in [('tower',raster_tower),('swfc',raster_swfc)]:
 P,N,G=fn();H,W=P.shape[:2];P=P.reshape(-1,3);N=N.reshape(-1,3);G=G.ravel()
 for mode,srcs,primary in [('day',['day-2-color','commons165'],'day-2-color'),('night',['owner-night-00','owner-night-02','owner-night-04','owner-night-05','owner-night-06'],'owner-night-06')]:
  potential=np.zeros(len(P),bool)
  for k in srcs:
   C=np.array(cams[k]['originMap']);v=C-P;v/=np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-9);potential|=(np.sum(v*N,axis=1)>.09)
  ids=np.flatnonzero(G&potential);p=P[ids];n=N[ids];colors=[];valid=[];faces=[];stats=[]
  for k in srcs:
   q=cams[k];shift=np.array(align[k][landmark]['shiftPixels']);ylim=align[k][landmark]['maximumSourceY'];folder=O/f'mode-{mode}-sources-private';raw=cv2.imread(str(folder/q['color']),cv2.IMREAD_UNCHANGED);im=raw[:,:,:3];C=np.array(q['originMap']);A=np.array(q['frameMap']);K=np.array(q['K']);co=(p-C)@A.T;xy=co[:,:2]/co[:,2,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]+shift
   x=xy[:,0].astype(np.float32);y=xy[:,1].astype(np.float32)
   controls=np.array(warp[k][landmark]['controls'])
   if len(controls)>2:
    mid=np.interp(y,controls[:,0],controls[:,1]);dx=np.interp(y,controls[:,0],controls[:,2]);scale=np.interp(y,controls[:,0],controls[:,3]);distance=np.maximum(controls[0,0]-y,y-controls[-1,0]);confidence=np.clip(1-distance/30,0,1)
    x=np.float32(x+confidence*(dx+(scale-1)*(x-mid)))
   alpha=sample(raw[:,:,3],x,y)
   col=sample(im,x,y).astype(np.float32);v=C-p;v/=np.linalg.norm(v,axis=1)[:,None];face=np.sum(v*n,axis=1)
   ok=(alpha>185)&(co[:,2]>50)&(face>.09)&(x>1)&(y>1)&(x<im.shape[1]-2)&(y<ylim)
   if mode=='day':
    # Estimate actual local sky color from the two bands beyond projected
    # landmark region; excludes much of sky and other strong highlight pixels.
    xmin,xmax=np.quantile(x,[.01,.99]);margin=max(30,(xmax-xmin)*.35);XX=np.arange(im.shape[1]);near=((XX>xmin-margin*2)&(XX<xmin-margin*.5))|((XX>xmax+margin*.5)&(XX<xmax+margin*2))
    sky=np.zeros((im.shape[0],3),np.float32)
    for iy in range(im.shape[0]):
     arr=im[iy,near]
     if len(arr):
      lum=arr.mean(1);pick=lum>=np.quantile(lum,.65);sky[iy]=np.median(arr[pick],axis=0)
     else:sky[iy]=[205,201,196]
    sy=np.clip(np.rint(y).astype(int),0,im.shape[0]-1);delta=abs(col-sky[sy]).mean(1)
    ok&=(delta>20)&(col.mean(1)>35)&(col.mean(1)<225)
   else:ok&=(col.max(1)>30)&(col.mean(1)>16)
   # Relax obsolete exact depth gates but reject strongly nearer foreground
   # if the old source depth map is available, sampling unshifted actual ray.
   depth=cv2.imread(str(folder/q['depth']),cv2.IMREAD_UNCHANGED)
   if depth is not None:
    z=depth[...,2]if depth.ndim==3 else depth
    z=z.astype(np.float32)/(65535 if z.dtype==np.uint16 else 255)*4096 # dtype handled below
    # Explicit original encoding most old depth maps 16bit, otherwise 8bit.
    orig=depth[...,2]if depth.ndim==3 else depth;z=orig.astype(np.float32)/(65535 if orig.dtype==np.uint16 else 255)*4096
    zx=(x/im.shape[1]*z.shape[1]).astype(np.float32);zy=(y/im.shape[0]*z.shape[0]).astype(np.float32);d=sample(z,zx,zy,cv2.INTER_NEAREST)
    ok&=~((d>5)&(d<co[:,2]*.65))
   colors.append(col);valid.append(ok);faces.append(face);stats.append({'source':k,'sourceNativeTexels':int(ok.sum())});print(landmark,mode,k,int(ok.sum()),flush=True)
  col=np.stack(colors);val=np.stack(valid);face=np.stack(faces);med=np.nanmedian(np.where(val[...,None],col,np.nan),axis=0)
  default=np.array([105.,100.,93.])if mode=='day'else np.array([29.,25.,22.]);med=np.where(np.isfinite(med),med,default)
  delta=abs(col-med[None]).mean(2);consistent=val&(delta<(35 if mode=='day'else 70));obs=val.sum(0)>0;coherent=consistent.sum(0)>=2
  primaryI=srcs.index(primary);score=face*1.5-delta*.009;score[primaryI]+=3.4;score[~val]=-1e6;k=score.argmax(0);selected=col[k,np.arange(len(ids))];selected[~obs]=default
  out=np.tile(default,(W*H,1));out[ids]=selected;out=out.reshape(H,W,3);m=np.zeros(W*H,bool);m[ids]=obs;m=m.reshape(H,W)
  # Complete bounded gaps by nearby actual color with soft same-height
  # reference fallback. Unseen night back/lower never inherits full lights.
  if landmark=='tower':
   masks=[(slice(None),slice(None))]
  else:masks=[(slice(None),slice(i*256,(i+1)*256))for i in range(6)]
  for ss in masks:
   M=m[ss];Q=out[ss]
   if M.sum()<30:continue
   dist,near=distance_transform_edt(~M,return_indices=True);row=np.nanmedian(np.where(M[...,None],Q,np.nan),axis=1);ii=np.flatnonzero(np.isfinite(row[:,0]))
   if mode=='day'and len(ii)>3:
    for ch in range(3):row[:,ch]=np.interp(np.arange(len(row)),ii,row[ii,ch])
    fallback=row[:,None,:]
   else:fallback=default
   alpha=np.clip(1-dist/55,0,1)[...,None];out[ss]=np.where(M[...,None],Q,alpha*Q[near[0],near[1]]+(1-alpha)*fallback)
  cv2.imwrite(str(O/f'east-{mode}-{landmark}-silhouette-native-private.png'),np.uint8(np.clip(out[::-1],0,255)))
  report.append({'mode':mode,'landmark':landmark,'observedTexels':int(obs.sum()),'twoSourceColorSupported':int(coherent.sum()),'atlas':[W,H],'coherentPrimary':primary,'sourceStats':stats})
(O/'east-two-tower-mode-silhouette-atlases-public.json').write_text(json.dumps({'limits':'Actual mode-specific source photo RGB, fixed CP959 geometry UV. Local training roof-anchor and alpha silhouette scanline lookup correction, conservative visible source region, residual occlusion and unobserved appearance explicitly inferred. Separate day/night whole-photo reserves excluded.','atlases':report},indent=2));print(report,flush=True)
