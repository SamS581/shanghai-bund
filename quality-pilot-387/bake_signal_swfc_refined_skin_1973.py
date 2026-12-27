"""Build and texture an explicit six-sided SWFC shell with a real trapezoid
through-opening. Actual native dusk source color only, source silhouette
and coarse independent stereo foreground gates. The lower join uses the
existing selected physical ring when available."""
import argparse,numpy as np,cv2,json
from pathlib import Path
from scipy.ndimage import distance_transform_edt
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,load,skyline_mask
ap=argparse.ArgumentParser();ap.add_argument('--lowerfile',default='');args=ap.parse_args();cv2.setNumThreads(3)
D=np.load(O/'east-swfc-aperture-area-fit-private.npz');p=D['outer'];portal=D['portal'];X0,Z0,phi,d,kt,ex,thickness=p;lo,hi,bw,tw,off=portal
join=260.;oldC=np.array([X0,Z0]);oldT=np.linspace(-np.pi,np.pi,8,endpoint=False);oldR=np.full(8,d);useOld=False
if args.lowerfile:
 raw=np.load(Path(args.lowerfile))['points'];levels=np.unique(raw[:,1]);join=float(levels[np.argmin(abs(levels-200))]);ring=raw[np.isclose(raw[:,1],join)][:,[0,2]]
 if len(ring)>=4:
  oldC=ring.mean(0);q=ring-oldC;oldT=np.arctan2(q[:,1],q[:,0]);oldR=np.linalg.norm(q,axis=1);i=np.argsort(oldT);oldT=oldT[i];oldR=oldR[i];oldPoly=q[i];useOld=True
print('lowerJoin',join,'oldC',oldC,'matched existing',useOld,flush=True)
def K(h):
 base=kt+(d-kt)*(1-np.clip(h/492,0,1)**ex);t=np.clip((h-382)/75,0,1);t=t*t*(3-2*t)
 return np.maximum(1.0,base*(1-(1-thickness)*t))
def localverts(h):
 k=K(h);vs=np.stack([np.stack([np.full_like(k,d),np.zeros_like(k)],axis=-1),np.stack([d-k,k],axis=-1),np.stack([-d+k,k],axis=-1),np.stack([np.full_like(k,-d),np.zeros_like(k)],axis=-1),np.stack([-d+k,-k],axis=-1),np.stack([d-k,-k],axis=-1)],axis=-2)
 return vs
def uvlocal(face,fraction,h):
 vs=localverts(h);ind=np.asarray(face,dtype=np.int32);ii=np.expand_dims(ind,axis=(-1,-2));A0=np.take_along_axis(vs,np.broadcast_to(ii,(*ind.shape,1,2)),axis=-2)[...,0,:];B0=np.take_along_axis(vs,np.broadcast_to(np.expand_dims((ind+1)%6,axis=(-1,-2)),(*ind.shape,1,2)),axis=-2)[...,0,:]
 return A0*(1-fraction[...,None])+B0*fraction[...,None]
def world(local,h):
 ca,sa=np.cos(phi),np.sin(phi);u,v=local[...,0],local[...,1];x=X0+u*ca-v*sa;z=Z0+u*sa+v*ca
 if useOld:
  theta=np.arctan2(z-Z0,x-X0);ray=np.stack([np.cos(theta),np.sin(theta)],axis=-1)
  # Exact ray intersection with old ordered ring polygon, not circular
  # interpolation between its four corners.
  r0=np.full(theta.shape,np.inf)
  for a0,b0 in zip(oldPoly,np.roll(oldPoly,-1,axis=0)):
   seg=b0-a0;den=ray[...,0]*seg[1]-ray[...,1]*seg[0];safe=np.where(abs(den)>1e-8,den,1e-8)
   dist=(a0[0]*seg[1]-a0[1]*seg[0])/safe;frac=(a0[0]*ray[...,1]-a0[1]*ray[...,0])/safe
   q=(dist>0)&(frac>=-1e-6)&(frac<=1+1e-6);r0=np.minimum(r0,np.where(q,dist,np.inf))
  rad=np.where(np.isfinite(r0),r0,np.interp(theta,oldT,oldR,period=2*np.pi))
  a=np.clip((h-join)/95,0,1);a=a*a*(3-2*a)
  x=x*a+(oldC[0]+rad*np.cos(theta))*(1-a);z=z*a+(oldC[1]+rad*np.sin(theta))*(1-a)
 return np.stack([x,h,z],axis=-1)
def width(h):return bw+(tw-bw)*np.clip((h-lo)/(hi-lo),0,1)
def portal_fracs(face,h):
 # Long v-positive side travels from +u to -u; opposite side reversed.
 k=K(h);L=d-k;half=width(h)/2
 a=(off-half+L)/(2*L);b=(off+half+L)/(2*L)
 if face==1:a,b=1-b,1-a
 return float(np.clip(a,.005,.995)),float(np.clip(b,.005,.995))
# Mesh perimeter side quads with true hole; all vertices carry explicit UVs.
verts=[];uv=[];faces=[];mats=[]
def point(face,t,h):
 q=uvlocal(np.array(face),np.array(t),np.array(h));return world(q,np.array(h))
def addquad(P,UV,mat):
 base=len(verts);verts.extend(P);uv.extend(UV);faces.append([base,base+1,base+2,base+3]);mats.append(mat)
def facequad(face,a,b,c,e,y0,y1):
 P=[point(face,a,y0),point(face,b,y0),point(face,e,y1),point(face,c,y1)]
 UV=[((face+a)/6,(y0-join)/(492-join)),((face+b)/6,(y0-join)/(492-join)),((face+e)/6,(y1-join)/(492-join)),((face+c)/6,(y1-join)/(492-join))]
 addquad(P,UV,0)
levels=np.unique(np.r_[np.linspace(join,492,105),lo,hi])
for y0,y1 in zip(levels[:-1],levels[1:]):
 h0=(y0+y1)/2
 for face in range(6):
  if face in [1,4] and lo<h0<hi:
   a0,b0=portal_fracs(face,y0);a1,b1=portal_fracs(face,y1);spans=[(0,a0,0,a1),(b0,1,b1,1)]
  else:spans=[(0,1,0,1)]
  for low0,high0,low1,high1 in spans:
   for t0,t1 in zip(np.linspace(0,1,9)[:-1],np.linspace(0,1,9)[1:]):
    a=low0+(high0-low0)*t0;b=low0+(high0-low0)*t1;c=low1+(high1-low1)*t0;e=low1+(high1-low1)*t1;facequad(face,a,b,c,e,y0,y1)
 # Interior portal side walls connect front and back real opening.
 if lo<h0<hi:
  for side in [-1,1]:
   P=[]
   for hy,sgn in [(y0,-1),(y0,1),(y1,1),(y1,-1)]:
    u=off+side*width(hy)/2;v=sgn*K(hy);P.append(world(np.array([u,v]),np.array(hy)))
   addquad(P,[(0,0),(1,0),(1,1),(0,1)],1)
# True opening top/bottom caps, not a dark painted rectangle.
for y in [lo,hi]:
 P=[world(np.array([off+su*width(y)/2,sv*K(y)]),np.array(y))for su,sv in [(-1,-1),(1,-1),(1,1),(-1,1)]]
 addquad(P,[(0,0),(1,0),(1,1),(0,1)],1)
vtop=localverts(np.array(492.));P=world(vtop,np.full(6,492.));center=P.mean(0);base=len(verts);verts.extend(P.tolist()+[center.tolist()]);uv.extend([(0,0)]*7)
for j in range(6):faces.append([base+j,base+(j+1)%6,base+6,base+6]);mats.append(1)
np.savez_compressed(O/'east-swfc-refined-geometry-private.npz',points=np.array(verts),uv=np.array(uv),faces=np.array(faces),materials=np.array(mats),joinHeight=join)
# Native photo texture atlas: six fixed face strips.
W,H=1536,1024;U,V=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);face=np.floor(U*6).astype(int);frac=U*6-face;Y=join+V*(492-join)
local=uvlocal(face,frac,Y);P=world(local,Y);Ptheta=world(uvlocal(face,np.clip(frac+.001,0,1),Y),Y);Py=world(uvlocal(face,frac,Y+.1),Y+.1)
N=np.cross(Py-P,Ptheta-P);mag=np.linalg.norm(N,axis=2,keepdims=True);N=N/np.maximum(mag,1e-8);flip=np.sum(N[...,[0,2]]*(P[...,[0,2]]-[X0,Z0]),axis=2)<0;N[flip]*=-1
hole=(np.isin(face,[1,4]))&(Y>=lo)&(Y<=hi)&(abs(local[...,0]-off)<width(Y)/2)
P=P.reshape(-1,3);N=N.reshape(-1,3);hole=hole.ravel()
# Only potential west-facing texels; other faces are physically inferred.
rows=[44,47,53,56,59,62,65,68,74,77,80,86,88];arc=np.array([np.dot(C[i]-C[64],A[0])for i in rows]);groups=np.linspace(arc.min(),arc.max(),4)
possible=np.zeros(len(P),bool)
for i in rows:
 v=C[i]-P;v/=np.linalg.norm(v,axis=1)[:,None];possible|=(np.sum(v*N,axis=1)>.10)
ids=np.flatnonzero(possible&~hole);worldP=P[ids];norm=N[ids];colors=[];valid=[];upperValid=[];lowerValid=[];facing=[];stats=[]
for i in rows:
 raw=cv2.imread(str(O/f'view{i:02d}-private.jpg'));im,_=load(i);sky=skyline_mask(im);co=(worldP-C[i])@A.T;xy=co[:,:2]/co[:,2,None]*F+[cx-.5,cy-.5];x=xy[:,0].astype('float32').reshape(-1,1);y=xy[:,1].astype('float32').reshape(-1,1)
 # cv2 remap inputs must be <32767 rows, use split chunks below.
 def sample(arr,x,y,mode):
  return np.concatenate([cv2.remap(arr,x[j:j+20000],y[j:j+20000],mode)[:,0]for j in range(0,len(x),20000)],axis=0)
 q=(np.array([X0,350,Z0])-C[i])@A.T;xc=float(q[0]/q[2]*F+cx-.5);m=np.zeros(sky.shape,np.uint8)
 for yy in range(278,395):
  line=sky[yy].astype(np.int8);runs=np.flatnonzero(np.diff(np.r_[0,line,0])!=0).reshape(-1,2);opts=[(l,r)for l,r in runs if 3<=r-l<=90 and l-6<=xc<=r+6]
  if opts:l,r=min(opts,key=lambda q:abs((q[0]+q[1])/2-xc));m[yy,l:r]=255
 m=cv2.erode(m,np.ones((3,3),np.uint8))
 col=sample(raw,x*2+.5,y*2+.5,cv2.INTER_LINEAR).astype(np.float32);mask=sample(m,x,y,cv2.INTER_NEAREST)>0
 # Sky portal is real geometry; reject pale sky pixels in source to keep
 # surrounding glass from inheriting the aperture or the sky silhouette.
 skycol=np.zeros((700,3),np.float32);xs=np.arange(1200)
 for yy in range(700):
  near=(~sky[yy])&(abs(xs-xc)>30)&(abs(xs-xc)<100);skycol[yy]=np.median(im[yy,near],axis=0)if near.any()else[220,194,182]
 yy=np.clip(np.rint(xy[:,1]).astype(int),0,699);sd=np.abs(col-skycol[yy]).mean(1)
 v=C[i]-worldP;v/=np.linalg.norm(v,axis=1)[:,None];f=np.sum(v*norm,axis=1);mask&=(co[:,2]>700)&(f>.10)&(sd>26)&(col.mean(1)<205)
 # Below this upper-tower region, the actual green foreground building often
 # appears. Do not texture it onto the WFC. Only depth-corroborated lower
 # pixels from separate source depth maps can enter the atlas.
 mask&=xy[:,1]<373
 lower=np.zeros(len(mask),bool)
 if i in [53,59,68,77]:
  dep=np.load(O/f'dense-ref{i}-private.npz')['depth'];z=sample(dep,x,y,cv2.INTER_NEAREST);mask&=~((z>0)&(z<co[:,2]*.82))
  lower=(xy[:,1]>=373)&(xy[:,1]<418)&(co[:,2]>700)&(f>.12)&(sd>25)&(col.mean(1)<205)&(z>0)&(abs(z-co[:,2])<np.minimum(80,co[:,2]*.06))
 upperValid.append(mask.copy());lowerValid.append(lower);mask|=lower
 colors.append(col);valid.append(mask);facing.append(f);stats.append({'row':i,'sourceTexels':int(mask.sum()),'lowerDepthTexels':int(lower.sum())});print(i,int(mask.sum()),flush=True)
co=np.stack(colors);valid=np.stack(valid);facing=np.stack(facing);med=np.nanmedian(np.where(valid[...,None],co,np.nan),axis=0);default=np.array([123.,112.,94.]);med=np.where(np.isfinite(med),med,default);delta=abs(co-med[None]).mean(2);good=valid&(delta<29);count=good.sum(0)
observed=((np.stack(upperValid)&good).sum(0)>0)|((np.stack(lowerValid)&good).sum(0)>=2);coherent=(count>=2)&observed;good&=observed[None,:];mask=np.zeros(W*H,bool);mask[ids]=observed;mask=mask.reshape(H,W)
for k,station in enumerate(groups):
 score=facing*1.5-abs(arc[:,None]-station)/max(np.ptp(arc),1)*2.5-delta*.012;score[~good]=-1e6;ii=score.argmax(0);c=co[ii,np.arange(len(ids))];c[~observed]=med[~observed]
 out=np.tile(default,(W*H,1));out[ids]=c;out=out.reshape(H,W,3)
 # Fill only within each planar side to avoid copying colors across edges.
 for face in range(6):
  sl=slice(face*256,(face+1)*256);M=mask[:,sl];Q=out[:,sl]
  if M.sum()<20:continue
  dist,near=distance_transform_edt(~M,return_indices=True);row=np.nanmedian(np.where(M[...,None],Q,np.nan),axis=1);ii=np.flatnonzero(np.isfinite(row[:,0]))
  for channel in range(3):row[:,channel]=np.interp(np.arange(H),ii,row[ii,channel])
  fade=np.clip(1-dist/60,0,1)[...,None];out[:,sl]=np.where(M[...,None],Q,fade*Q[near[0],near[1]]+(1-fade)*row[:,None,:])
 cv2.imwrite(str(O/f'east-swfc-refined-radiance{k}-private.png'),np.uint8(np.clip(out[::-1],0,255)))
cv2.imwrite(str(O/'east-swfc-refined-observed-mask-private.png'),np.uint8(mask[::-1])*255)
np.savez_compressed(O/'east-swfc-refined-angular-private.npz',anchors=groups)
rep={'upperThicknessFactor':float(thickness),'joinHeightM':join,'matchedOldLowerRing':useOld,'meshFaces':len(faces),'truePortalInteriorFaces':int(np.sum(np.array(mats)>0)),'sourceRows':rows,'observedTexels':int(observed.sum()),'twoSourceSupportedTexels':int(coherent.sum()),'atlas':[W,H],'sourceSamples':stats,'limits':'Original architect-informed physical six-sided shell and a real portal. Actual calibrated training dusk radiance, sky/foreground gates. Unobserved face color and lower transition inferred. Final whole reserves not used.'}
(O/'east-swfc-refined-texture-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
