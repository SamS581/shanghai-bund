"""Bake actual source-native foliage radiance to small 3D canopy-core
surface faces, using independently observed depth/vegetation and facing
normal gates. Unsupported faces/pixels remain transparent; no color fills."""
import json,numpy as np,cv2,time
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(1)
p=Path('quality-pilot-387');q=p/'central-canopy-738';out=p/'central-canopy-739';out.mkdir(exist_ok=True);D=np.load(q/'canopy-core-private.npz');V=D['vertices'];F=D['quads'];P=V[F];center=P.mean(1);normal=np.cross(P[:,1]-P[:,0],P[:,3]-P[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and 20<q['cameraLocalM'][2]<145]
best=np.zeros(len(F),'f4');assignment=np.full(len(F),-1,'i4');support=np.zeros(len(F),'i2');silhouette=np.zeros(len(F),'i2');resid=np.full(len(F),100.,'f4')
def angular(P,C,R):
 Y=(P-C)@R;d=np.linalg.norm(Y,axis=-1);u=(np.arctan2(Y[...,0],-Y[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(Y[...,1]/np.maximum(d,1e-8),-1,1))/np.pi;return u,v,d
for i,pose in enumerate(poses):
 id=pose['id'];C=np.array(pose['cameraLocalM']);R=np.array(pose['rotationCameraToWorld']);u,v,d=angular(center,C,R);cos=((C-center)*normal).sum(1)/np.maximum(d,1e-5)
 L=np.array(Image.open(Path('capture/train')/(id+'-labels.png')));mask=cv2.erode((L==8).astype('u1'),np.ones((3,3),'u1'));lv=np.clip((v*L.shape[0]).astype(int),0,L.shape[0]-1);lu=(u*L.shape[1]).astype(int)%L.shape[1];veg=mask[lv,lu]>0
 a=np.load(Path('capture/depth')/(id+'.npz'));h,w=a['shape'];z=np.zeros(h*w,'f4');z[a['index']]=a['depth'];z=z.reshape(h,w);dist,I=distance_transform_edt(z<=0,return_indices=True);vv=np.clip((v*h).astype(int),0,h-1);uu=(u*w).astype(int)%w;dd=z[I[0,vv,uu],I[1,vv,uu]];r=np.abs(d-dd)
 silhouette+=(veg)&(cos>.12)&(d<48);ok=(veg)&(cos>.18)&(d<48)&(dist[vv,uu]<3.4)&(r<1.05)&(dd>0)
 support+=ok;score=np.where(ok,np.maximum(cos,0)**1.6*np.exp(-r/.65)/np.sqrt(np.maximum(d,1)),0);take=score>best;assignment[take]=i;best[take]=score[take];resid[take]=r[take]
 print('source',i,'assigned',int((assignment>=0).sum()),flush=True)
# Require one accurate visible source plus a second camera support for
# conservative use; otherwise no actual radiance assumed.
assignment[(support<1)|(silhouette<3)]=-1
T=12;pad=1;step=T+2*pad;cols=int(np.ceil(np.sqrt(len(F))));rows=int(np.ceil(len(F)/cols));W=cols*step;H=rows*step
atlas=np.zeros((H,W,4),'u1');U,V0=np.meshgrid((np.arange(T)+.5)/T,(np.arange(T)[::-1]+.5)/T);U=U[None,:,:,None];V0=V0[None,:,:,None]
valid_pixels=0
for i,pose in enumerate(poses):
 ids=np.where(assignment==i)[0]
 if not len(ids):continue
 id=pose['id'];C=np.array(pose['cameraLocalM']);R=np.array(pose['rotationCameraToWorld']);im=np.array(Image.open(Path('native-route-train')/(id+'.jpg')).convert('RGB'));L=np.array(Image.open(Path('capture/train')/(id+'-labels.png')))
 for k in range(0,len(ids),800):
  J=ids[k:k+800];P0=P[J];a=P0[:,0,None,None,:];b=P0[:,1,None,None,:];c=P0[:,2,None,None,:];d=P0[:,3,None,None,:];PP=(1-U)*(1-V0)*a+U*(1-V0)*b+U*V0*c+(1-U)*V0*d
  u,v,dd=angular(PP,C,R)
  shape=(len(J)*T,T);sx=(u*im.shape[1]-.5).reshape(shape).astype('f4');sy=(v*im.shape[0]-.5).reshape(shape).astype('f4');rgb=cv2.remap(im,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).reshape(len(J),T,T,3)
  lv=np.clip((v*L.shape[0]).astype(int),0,L.shape[0]-1);lu=(u*L.shape[1]).astype(int)%L.shape[1];sem=L[lv,lu]==8
  rgb0=rgb/255.;mx=rgb0.max(-1);# reject clearly sky-like/bright non-green contamination
  bad=((rgb0[...,2]>rgb0[...,1]*1.3+.025)&(mx>.22))|((rgb0[...,0]>rgb0[...,1]*2.6+.04)&(mx>.22))|(mx>.45)
  lum=rgb0@np.array([.2126,.7152,.0722]);quality=np.clip((.34-lum)/.12,0,1);edge=np.minimum.reduce(np.meshgrid(np.arange(T),np.arange(T))) if False else np.minimum.reduce([np.tile(np.arange(T),(T,1)),np.tile(np.arange(T)[::-1],(T,1)),np.tile(np.arange(T)[:,None],(1,T)),np.tile(np.arange(T)[::-1,None],(1,T))]);edge=np.clip((edge+.3)/1.6,0,1);alpha=np.uint8(255*(sem&~bad)*quality*edge[None])
  valid_pixels+=int((alpha>0).sum())
  RGBA=np.concatenate((rgb,alpha[...,None]),axis=-1);RGBA=np.pad(RGBA,((0,0),(pad,pad),(pad,pad),(0,0)),mode='edge')
  for fi,tile in zip(J,RGBA):
   yy=(fi//cols)*step;xx=(fi%cols)*step;atlas[yy:yy+step,xx:xx+step]=tile
 print('baked camera',i,len(ids),'faces',flush=True)
Image.fromarray(atlas).save(out/'canopy-native-radiance-atlas.png')
np.savez_compressed(out/'assignment-private.npz',assignment=assignment,support=support,silhouette=silhouette,depthResidualM=resid)
report={'faces':len(F),'assignedFaces':int((assignment>=0).sum()),'medianSourceDepthResidualM':float(np.median(resid[assignment>=0])) if np.any(assignment>=0) else None,'sourceNativeTexelsResampled':valid_pixels,'atlasSize':[W,H],'tileSize':T,'padding':pad,'cols':cols,'limits':'Actual original-resolution training pixels, measured 3D core from independently supported centers; at least one direct depth-aligned source and three semantic views per textured facet, no holdout data. The underlying 3D surface is inferred within observed foliage clusters; unsupported face/pixel transparent. Need actual render and translation checks.'};(out/'bake-report-private.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
