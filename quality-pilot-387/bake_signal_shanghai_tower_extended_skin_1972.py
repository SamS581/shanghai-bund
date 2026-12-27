"""Native dusk image color on calibrated physical Shanghai Tower shell.
Only actual training images, no whole-photo reserves or validation cameras.
The 45->605 m taper/twist comes from the architect's geometry description;
crown shape is a bounded inferred profile. Semantic source silhouette,
view direction and depth sanity checks reject sky/adjacent buildings."""
import numpy as np,cv2,json
from scipy.ndimage import distance_transform_edt
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,load,skyline_mask
cv2.setNumThreads(3)
p=np.load(O/'east-shanghai-tower-crown-fit-private.npz')['p'];X0,Z0,R0,phi,amp,sign,crown=p
D=np.load(O/'tower-current-ShanghaiTowerphysicallowershell-private.npz')['points'];join=float(np.unique(D[:,1])[20]);top=D[np.isclose(D[:,1],join)][:,[0,2]]
roofQ=np.load(O/'east-shanghai-tower-roof-contour-private.npz')['crown']
thetaOld=np.arctan2(top[:,1]-Z0,top[:,0]-X0);rOld=np.linalg.norm(top-[X0,Z0],axis=1);sort=np.argsort(thetaOld);thetaOld=thetaOld[sort];rOld=rOld[sort]
def surface(theta,h):
 scale=.5586**np.clip((h-45)/560,-.081,1.05);angle=theta+phi+sign*2*np.pi/3*np.clip((h-45)/560,-.081,1.05)
 notch=np.exp(-.5*(np.angle(np.exp(1j*(theta+2*np.pi/3)))/.095)**2)
 rad=R0*(1+amp*np.cos(3*theta)-.075*notch)*scale
 x=X0+rad*np.cos(angle);z=Z0+rad*np.sin(angle)
 # Smoothly attach to existing actual lower-shell ring at 310m. This
 # transition is inferred and occupies only the lower occluded part.
 rr=np.interp((angle+np.pi)%(2*np.pi)-np.pi,thetaOld,rOld,period=2*np.pi);a=np.clip((h-join)/100,0,1);a=a*a*(3-2*a)
 x=x*a+(X0+rr*np.cos(angle))*(1-a);z=z*a+(Z0+rr*np.sin(angle))*(1-a)
 return np.stack([x,h,z],axis=-1)
def roof(theta):
 q=roofQ;T0=np.linspace(0,2*np.pi,257)
 def shape(t):return np.cos(t-q[0])+q[1]*np.cos(2*t)+q[2]*np.sin(2*t)+q[3]*np.cos(3*t)+q[4]*np.sin(3*t)
 z=shape(T0);v=(shape(theta)-z.min())/(z.max()-z.min())
 return q[5]+(632-q[5])*v
W,H=1024,1024;U,V=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H)
T=U*2*np.pi;Y=join+V*(roof(T)-join)
P=surface(T,Y);Pth=surface(T+.001,Y);Py=surface(T,Y+.1)
N=np.cross(Py-P,Pth-P);N/=np.linalg.norm(N,axis=2,keepdims=True);signN=np.sum(N[...,[0,2]]*(P[...,[0,2]]-[X0,Z0]),axis=2)<0;N[signN]*=-1
P=P.reshape(-1,3);N=N.reshape(-1,3)
rows=[44,47,53,56,59,62,65,68,74,77,80,86,88];face=[];colors=[];valid=[];lowerValid=[];upperValid=[];records=[]
for i in rows:
 raw=cv2.imread(str(O/f'view{i:02d}-private.jpg'));im,_=load(i);sky=skyline_mask(im);co=(P-C[i])@A.T;xy=co[:,:2]/co[:,2,None]*[F,F]+[cx-.5,cy-.5]
 # Actual skyline silhouette connected to the tower central axis. Select
 # a narrow connected run at each height and reject unrelated buildings.
 w=np.array([X0,350,Z0]);q=(w-C[i])@A.T;xc=float(q[0]/q[2]*F+cx-.5)
 m=np.zeros(sky.shape,np.uint8)
 for y in range(140,396):
  line=sky[y].astype(np.int8);runs=np.flatnonzero(np.diff(np.r_[0,line,0])!=0).reshape(-1,2)
  options=[(l,r)for l,r in runs if 3<=r-l<=85 and l-7<=xc<=r+7]
  if options:
   l,r=min(options,key=lambda q:abs((q[0]+q[1])/2-xc));m[y,l:r]=255
 # Existing actual masks for reference anchors are a stronger safeguard.
 if i in [53,77]:
  z=np.load(O/f'landmark-{i}-Shanghai-Tower-upper-private.npz');mm=np.zeros_like(m);mm[z['y'],z['x']]=255;m&=mm
 m=cv2.erode(m,np.ones((3,3),np.uint8))
 u=xy[:,0].astype('float32').reshape(H,W);v=xy[:,1].astype('float32').reshape(H,W)
 col=cv2.remap(raw,u*2+.5,v*2+.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).reshape(-1,3).astype(np.float32)
 gate=cv2.remap(m,u,v,cv2.INTER_NEAREST).reshape(-1)>0
 # Direct source sky-colour rejection at each image row. Boundary masks can
 # alias a few sky pixels even when the geometry is inside the run.
 xx=np.arange(im.shape[1]);skycol=np.empty((im.shape[0],3),np.float32)
 for iy in range(im.shape[0]):
  local=(~sky[iy])&(abs(xx-xc)>38)&(abs(xx-xc)<112)
  skycol[iy]=np.median(im[iy,local],axis=0) if local.any() else (220,194,182)
 sy=np.clip(np.rint(xy[:,1]).astype(int),0,im.shape[0]-1)
 skyDelta=np.abs(col-skycol[sy]).mean(1)
 gate&=(skyDelta>23)&(col.mean(1)<190)
 view=C[i]-P;view/=np.linalg.norm(view,axis=1)[:,None];facing=np.sum(view*N,axis=1);gate&=(co[:,2]>400)&(facing>.08)
 # Prior stereo rejects strong foreground occlusion. For four independently
 # processed reference maps, a near-exact source depth also permits actual
 # photographed lower curtainwall color, without confusing nearby foreground
 # buildings for the tower. Never assert lower color from depth-less views.
 lower=np.zeros(len(P),bool)
 if i in [53,59,68,77]:
  dep=np.load(O/f'dense-ref{i}-private.npz')['depth'];d=cv2.remap(dep,u,v,cv2.INTER_NEAREST).reshape(-1)
  gate&=~((d>0)&(d<co[:,2]*.82))
  # Additional lower body: must be corroborated by an independent measured
  # depth map at the actual source pixel or its immediate pixel neighbor.
  goodD=dep>0;dist,near=distance_transform_edt(~goodD,return_indices=True);nearD=dep[near[0],near[1]];nearD[dist>1.5]=0
  dd=cv2.remap(nearD,u,v,cv2.INTER_NEAREST).reshape(-1)
  lower=(xy[:,1]>=393)&(xy[:,1]<520)&(co[:,2]>600)&(facing>.12)&(dd>0)&(abs(dd-co[:,2])<np.minimum(75,co[:,2]*.055))&(skyDelta>18)&(col.mean(1)<192)
 upperValid.append(gate.copy());lowerValid.append(lower);gate|=lower
 colors.append(col);valid.append(gate);face.append(facing)
 records.append({'row':i,'sourceObservedTexels':int(gate.sum()),'additionalLowerDepthTexels':int(lower.sum())})
 print(i,int(gate.sum()),flush=True)
col=np.stack(colors);val=np.stack(valid);face=np.stack(face);med=np.nanmedian(np.where(val[...,None],col,np.nan),axis=0);default=np.array([119.,111.,99.]);med=np.where(np.isfinite(med),med,default)
delta=np.mean(abs(col-med[None]),axis=2);good=val&(delta<27)
count=good.sum(0)
uvgood=np.stack(upperValid)&good;lvgood=np.stack(lowerValid)&good
both=lvgood.sum(0)>=2
observed=(uvgood.sum(0)>=1)|both;coherent=count>=2
# Reject uncorroborated lower-only texels before choosing a source.
good&=observed[None,:]
added=both&~(uvgood.sum(0)>=1)
print('ADDITIONAL CORROBORATED LOWER TEXELS',int(added.sum()),flush=True)
# Native photos favored by view station without blending away panel detail.
# All groups use the very same physical coordinates and image mask.
arc=np.array([np.dot(C[i]-C[64],A[0]) for i in rows]);groups=np.linspace(arc.min(),arc.max(),4)
report=[]
for k,center in enumerate(groups):
 score=face*1.5-abs(arc[:,None]-center)/max(np.ptp(arc),1)*2.8-delta*.012;score[~good]=-1e6;best=score.argmax(0);c=col[best,np.arange(len(P))];c[~observed]=med[~observed]
 out=c.reshape(H,W,3);mask=observed.reshape(H,W);dist,near=distance_transform_edt(~mask,return_indices=True);bfill=(~mask)&(dist<=48);# Inferred continuation uses observed row-wise facade color, with
 # nearest actual texels feathered over a bounded angular/height distance.
 row=np.nanmedian(np.where(mask[...,None],out,np.nan),axis=1);ids=np.flatnonzero(np.isfinite(row[:,0]));assert len(ids)>20
 for channel in range(3):row[:,channel]=np.interp(np.arange(H),ids,row[ids,channel])
 fallback=np.broadcast_to(row[:,None,:],out.shape).copy()
 blend=np.clip(1-dist/75,0,1)[...,None]
 continuation=blend*out[near[0],near[1]]+(1-blend)*fallback
 out[~mask]=continuation[~mask]
 # Array coordinates y increasing upward; image files are stored top first.
 cv2.imwrite(str(O/f'east-shanghai-tower-extended-radiance{k}-private.png'),np.uint8(np.clip(out[::-1],0,255)))
 report.append({'anchorMapLateral':float(center),'observed':int(mask.sum()),'twoSourceSupported':int(coherent.sum()),'boundedFill':int(bfill.sum())})
# Separate observation mask for debugging; not baked to private scene as data.
cv2.imwrite(str(O/'east-shanghai-tower-extended-observed-mask-private.png'),np.uint8(mask[::-1])*255)
# Exact mesh coordinates and UVs match sampled parameterization.
theta=np.linspace(0,2*np.pi,129);v=np.linspace(0,1,129);tt,vv=np.meshgrid(theta,v);hh=join+vv*(roof(tt)-join);Pmesh=surface(tt,hh)
np.savez_compressed(O/'east-shanghai-tower-extended-geometry-private.npz',points=Pmesh,uv=np.stack([tt/(2*np.pi),vv],axis=-1),anchors=groups,joinHeight=join)
r={'additionalCorroboratedLowerTexels':int(added.sum()),'trainingRows':rows,'joinHeightM':join,'nativeAtlas':[W,H],'observedTexels':int(observed.sum()),'twoSourceSupportedTexels':int(coherent.sum()),'sourceSamples':records,'groups':report,'limits':'Mode-specific captured dusk radiance, native whole training pixels and conservative silhouettes. Unobserved back and lower transition inferred from same-height observed color, with feathered actual native detail. Earlier lower ring joined at approximately 200m and blended over 100m; full roof-contour fit used. Fixed shape, no reserve colors. Four independently measured stereo maps permit additional lower colors only with >=2-source agreement. Full actual rendering pending.'}
(O/'east-shanghai-tower-extended-texture-public.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
