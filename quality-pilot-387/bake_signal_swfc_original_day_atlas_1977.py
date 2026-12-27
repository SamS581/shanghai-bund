"""Native day/night color on exact selected physical Shanghai Tower and SWFC
geometry. Use training source photos only, local roof-anchor lookup
registration; actual mode colors never derived from dusk. Source alpha,
conservative sky and foreground bounds and view facing. Geometry unchanged."""
import cv2,numpy as np,json
from pathlib import Path
from scipy.ndimage import distance_transform_edt
O=Path('quality-pilot-387/journey-expansion-1493/signal-east-multiview-1958');cams=json.load(open(O/'east-mode-corrected-cameras-private.json'));align=json.load(open(O/'east-two-tower-mode-local-texture-registration-private.json'));cv2.setNumThreads(3)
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
 return np.concatenate([cv2.remap(im,np.float32(x[j:j+22000,None]),np.float32(y[j:j+22000,None]),mode)[:,0]for j in range(0,len(x),22000)],axis=0)

# Only WFC daytime, original full-resolution source photographs. Do not
# copy warm foreground hotels into dark WFC, or sample the real sky portal.
reg=json.load(open(O/'east-swfc-original-day-source-alignment-private.json'))
P,N,G=raster_swfc();height,width=P.shape[:2];P=P.reshape(-1,3);N=N.reshape(-1,3);G=G.ravel()
ids=np.flatnonzero(G);p=P[ids];n=N[ids];colors=[];valid=[];facing=[];stats=[]
for k,q0 in reg.items():
 q=cams[k];C=np.array(q['originMap']);R=np.array(q['frameMap']);K=np.array(q['K']);H=np.array(q0['imageTransform']);native=cv2.imread(str(O/'mode-day-sources-private'/q0['sourceOriginal']),cv2.IMREAD_COLOR);W,Hh=q0['previewDimensions'];co=(p-C)@R.T;xy=co[:,:2]/co[:,2,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
 uv=np.c_[xy,np.ones(len(xy))]@H.T;uv=uv[:,:2]/uv[:,2,None]
 x=uv[:,0].astype(np.float32);y=uv[:,1].astype(np.float32);sxy=np.array([native.shape[1]/W,native.shape[0]/Hh])
 col=sample(native,x*sxy[0],y*sxy[1]).astype(np.float32);vec=C-p;vec/=np.maximum(np.linalg.norm(vec,axis=1)[:,None],1e-7);face=np.sum(vec*n,axis=1)
 ok=(co[:,2]>50)&(face>.055)&(x>1)&(x<W-2)&(y>1)&(y<float(q0['maximumY']))&(p[:,1]>340)
 # Known actual warm neighboring hotel and heritage roofs obscure lower
 # WFC, so reject bright yellow/red samples at all heights.
 b,g,r=col.T;ok&=~((r>b+12)&(r>72)&(g>b+6));ok&=(col.mean(1)>14)
 # Exclude sky through the actual source aperture (manual front corners).
 hole=np.zeros((Hh,W),np.uint8);cv2.fillConvexPoly(hole,np.int32(np.rint(q0['portalPolygon'])),255)
 # A one-pixel eroded inner portal avoids trimming true blue facade edge.
 hole=cv2.erode(hole,np.ones((3,3),np.uint8));ok&=sample(hole,x,y,cv2.INTER_NEAREST)<128
 # Exterior actual night sky typically neutral/dark gray. Keep real
 # glass interiors and blue rim where geometry supports; outside projected
 # front roof allow only blue-tinted evidence, avoiding far oblique sides.
 sky=sample(native,np.float32(np.clip((np.median(q0['trainingControls'],axis=0)[0]-60)*sxy[0]+np.zeros(len(x)),1,native.shape[1]-2)),y*sxy[1])
 blue=b-r>9;delta=np.mean(abs(col-sky),axis=1)
 ok&=(delta>16)&(col.mean(1)<223)&(col.mean(1)>40)
 colors.append(col);valid.append(ok);facing.append(face);stats.append({'source':k,'acceptedNativeTexels':int(ok.sum()),'actualNativeSize':[native.shape[1],native.shape[0]]})
 print(k,int(ok.sum()),flush=True)
col=np.stack(colors);val=np.stack(valid);faces=np.stack(facing);med=np.nanmedian(np.where(val[...,None],col,np.nan),axis=0);default=np.array([132.,119.,107.]);med=np.where(np.isfinite(med),med,default)
delta=abs(col-med[None]).mean(2);consistent=val&(delta<40);obs=val.sum(0)>0;coherent=consistent.sum(0)>=2
primary=list(reg).index('day-2-color');score=faces*1.5-delta*.025;score[primary]+=1.1;score[~val]=-1e6;k=score.argmax(0);selected=col[k,np.arange(len(ids))];selected[~obs]=default
out=np.tile(default,(height*width,1));out[ids]=selected;out=out.reshape(height,width,3);m=np.zeros(height*width,bool);m[ids]=obs;m=m.reshape(height,width)
# Keep unsupported portions explicitly inferred. Continue dim local glass
# down the shell, never extrapolate observed window rows across unknown faces.
for i in range(6):
 sl=(slice(None),slice(i*256,(i+1)*256));M=m[sl];Q=out[sl]
 if M.sum()<30:continue
 dist,near=distance_transform_edt(~M,return_indices=True);a=np.clip(1-dist/45,0,1)[...,None];out[sl]=np.where(M[...,None],Q,a*Q[near[0],near[1]]+(1-a)*default)
cv2.imwrite(str(O/'east-day-swfc-original-native-private.png'),np.uint8(np.clip(out[::-1],0,255)))
cv2.imwrite(str(O/'east-day-swfc-original-observed-private.png'),np.uint8(m[::-1])*255)
rep={'limits':'Actual full-resolution daytime training images, local source-only roof/portal mapping, reject warm nearer architecture and enclosed sky. Same physical shell, inferred neutral unobserved glass rather than copying light everywhere.','observedTexels':int(obs.sum()),'twoSourceColorSupported':int(coherent.sum()),'atlas':[width,height],'sourceStats':stats}
(O/'east-swfc-original-day-atlas-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
