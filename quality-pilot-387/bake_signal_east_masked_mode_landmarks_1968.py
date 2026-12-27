"""Bake day/night photographed surface radiance directly onto the same selected
curved gold geometry and green-high upper plane, after recovering source camera
crop calibration. Bypasses obsolete narrow old-model depth gates, but keeps
source visibility/non-sky rejection, actual normals and photographed coverage.
No new whole-photo reserves consulted.
"""
import cv2,numpy as np,json
from scipy.ndimage import distance_transform_edt
from pathlib import Path
O=Path('journey-expansion-1493/signal-east-multiview-1958');cams=json.load(open(O/'east-mode-corrected-cameras-private.json'));cv2.setNumThreads(5)
gold=json.load(open(O/'east-gold-cylinder-fit-public.json'));cx,cz=gold['worldCenterXZ'];R=gold['radiusMeters'];bottom,top=gold['estimatedVisibleFacadeHeightRange']
# UV world sample grids
W,H=1280,768;xx,yy=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);th=xx.ravel()*2*np.pi;ht=top-(top-bottom)*yy.ravel()
G=np.c_[cx+R*np.cos(th),ht,cz+R*np.sin(th)];GN=np.c_[np.cos(th),np.zeros(len(th)),np.sin(th)]
D=np.load(O/'east-selected-green-high53-private.npz');v=D['position'];uv=D['uv'];x=np.rint(uv[:,0]*1200-.5).astype(int);y=np.rint((1-uv[:,1])*700-.5).astype(int)
label=np.zeros((700,1200),np.uint8);label[y,x]=1;label=cv2.resize(label,(2400,1400),interpolation=cv2.INTER_NEAREST);gy,gx=np.nonzero(label)
# derive exact physical plane to position every native UV texel from old source53 frame
A=np.load(O/'east-training-triangulation-private.npz')['A'];C=np.load(Path('journey-expansion-1493/west-full-feature-refine-1559/west-full-corrected-1559-private.npz'))['C'];p=(v-C[53])@A.T;a=np.linalg.lstsq(np.c_[p[:,:2],np.ones(len(p))],p[:,2],rcond=None)[0];rx=(gx+.5-1200)/1350;ry=(gy+.5-1092)/1350;z=a[2]/(1-a[0]*rx-a[1]*ry);P=np.c_[rx*z,ry*z,z]@A+C[53]
normal=np.array([-a[0],-a[1],1.])@A;normal/=np.linalg.norm(normal);normal=-normal if normal@(C[53]-P.mean(0))<0 else normal;PN=np.tile(normal,(len(P),1))
def sample(im,x,y):
 a=np.floor(x).astype(int);b=np.floor(y).astype(int);dx=x-a;dy=y-b;ok=(a>=0)&(a<im.shape[1]-1)&(b>=0)&(b<im.shape[0]-1);a=np.clip(a,0,im.shape[1]-2);b=np.clip(b,0,im.shape[0]-2)
 col=im[b,a]*(1-dx[:,None])*(1-dy[:,None])+im[b,a+1]*dx[:,None]*(1-dy[:,None])+im[b+1,a]*(1-dx[:,None])*dy[:,None]+im[b+1,a+1]*dx[:,None]*dy[:,None]
 return col,ok

# Manually delineated conservative actual visible building face interiors in source previews.
# No final held-out photos were inspected; these are the existing training mode anchors.
polys={
 'day-2-color':{'scale':.5,'gold':[[798,363],[861,356],[866,548],[798,550]],'green-high':[[545,350],[599,336],[622,340],[640,402],[547,410]]},
 'commons165':{'scale':900/4032,'gold':[[537,238],[598,232],[602,332],[541,342]],'green-high':[[390,249],[429,230],[449,236],[451,292],[392,298]]},
 'owner-night-00':{'scale':800/1536,'gold':[[542,308],[562,303],[568,353],[543,355]],'green-high':[[436,289],[465,282],[476,311],[439,317]]},
 'owner-night-02':{'scale':650/1536,'gold':[[391,291],[413,286],[418,335],[394,340]],'green-high':[[289,274],[317,269],[329,298],[291,301]]},
 'owner-night-04':{'scale':800/1536,'gold':[[570,328],[596,323],[611,392],[571,398]],'green-high':[[424,304],[469,299],[480,337],[429,340]]},
 'owner-night-05':{'scale':800/1536,'gold':[[644,322],[670,318],[692,400],[645,409]],'green-high':[[464,287],[516,280],[534,330],[466,334]]},
 'owner-night-06':{'scale':800/1536,'gold':[[644,339],[677,332],[699,438],[649,445]],'green-high':[[447,309],[502,303],[522,354],[452,361]]}
}

reports=[]
for mode in ['day','night']:
 sourceNames=['day-2-color','commons165'] if mode=='day'else ['owner-night-00','owner-night-02','owner-night-04','owner-night-05','owner-night-06']
 for name,points,normals,dims in [('gold',G,GN,(H,W)),('green-high',P,PN,(1400,2400))]:
  F=[]
  for s in sourceNames:
   q=cams[s];v=np.array(q['originMap'])-points;v/=np.linalg.norm(v,axis=1)[:,None];F.append(np.sum(v*normals,axis=1))
  face=np.stack(F);visible=face.max(0)>.13;ids=np.flatnonzero(visible);world=points[ids];faces=face[:,ids]
  colors=[];valid=[];stats=[]
  for i,s in enumerate(sourceNames):
   q=cams[s];folder=O/f'mode-{mode}-sources-private';im=cv2.imread(str(folder/q['color']),cv2.IMREAD_UNCHANGED);frame=np.array(q['frameMap']);K=np.array(q['K']);v=(world-np.array(q['originMap']))@frame.T;pix=v[:,:2]/v[:,2,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
   c,ok=sample(im,pix[:,0],pix[:,1]);ok&=(v[:,2]>30)&(faces[i]>.13)
   rgb=c[:,:3]
   # conservative actual source building mask, not obsolete old-model depth gate.
   spec=polys[s];m=np.zeros(im.shape[:2],np.uint8);cv2.fillConvexPoly(m,np.rint(np.array(spec[name])/spec['scale']).astype(np.int32),255)
   mx=np.clip(np.rint(pix[:,0]).astype(int),0,im.shape[1]-1);my=np.clip(np.rint(pix[:,1]).astype(int),0,im.shape[0]-1);ok&=m[my,mx]>0
   hsv=cv2.cvtColor(np.uint8(np.clip(rgb,0,255)).reshape(-1,1,3),cv2.COLOR_BGR2HSV).reshape(-1,3)
   # Day sources may contain trees/sky in front. Corrected target projection is
   # inside actual building, discard saturated green vegetation and bright sky.
   if mode=='day':
    if name=='gold':ok&=~((hsv[:,0]>32)&(hsv[:,0]<93)&(hsv[:,1]>48));ok&=(hsv[:,2]<235)&(hsv[:,2]>45)
    else:ok&=(hsv[:,2]<180)&(hsv[:,2]>30)
    # Existing Commons photo has real foreground foliage; old depth catches only
    # strongly nearer geometry, never require old precise depth on corrected facade.
    if s=='commons165':
     dep=cv2.imread(str(folder/q['depth']),cv2.IMREAD_UNCHANGED);dep=dep[...,2]if dep.ndim==3 else dep
     if dep.dtype==np.uint16:dd=dep.astype(float)/65535*4096
     else:dd=dep.astype(float)/255*4096
     u=np.clip(np.rint(pix[:,0]/im.shape[1]*dep.shape[1]).astype(int),0,dep.shape[1]-1);y=np.clip(np.rint(pix[:,1]/im.shape[0]*dep.shape[0]).astype(int),0,dep.shape[0]-1);old=dd[y,u]
     ok&=~((old>5)&(old<v[:,2]*.68))
   else:
    # Night input is already a photographed skyline cutout: RGB outside the
    # retained source region is black. Allow actual facade RGB despite obsolete
    # gate alpha; dark/unseen pixels are not asserted as measurements.
    ok&=(rgb.max(1)>20)
   colors.append(rgb.astype(np.float32));valid.append(ok);stats.append({'source':s,'geometryVisiblePhotoTexels':int(ok.sum()),'oldAlphaSupportedAmongValid':int((ok&(c[:,3]>16)).sum())if c.shape[1]>3 else 0})
  c=np.stack(colors);v=np.stack(valid);med=np.nanmedian(np.where(v[:,:,None],c,np.nan),axis=0);default=np.array([110.,135.,139.])if mode=='day' and name=='gold' else np.array([87.,100.,98.])if mode=='day' else np.array([35.,24.,26.]);med=np.where(np.isfinite(med),med,default)
  delta=abs(c-med[None]).mean(2);good=v&(delta<(40 if mode=='day' else 65));count=good.sum(0)
  # Day full unoccluded corrected source preferred; night preferred actual
  # coherent single screen capture 06, with remaining sources only filling/supporting.
  priority=np.array([1.6,.15] if mode=='day' else [.0,.05,.12,.24,1.40])[:,None]
  score=faces*1.4+priority*2.5-delta*.009;score[~v]=-1e6;k=score.argmax(0);col=c[k,np.arange(len(ids))];col[v.sum(0)==0]=med[v.sum(0)==0];count=np.maximum(count,(v.sum(0)>0).astype(int))
  if name=='gold':
   out=np.tile(default,(H*W,1));out[ids]=col;out=out.reshape(H,W,3);mask=np.zeros(H*W,bool);mask[ids]=count>0;mask=mask.reshape(H,W);dist,near=distance_transform_edt(~mask,return_indices=True);fill=(~mask)&(dist<=70);out[fill]=out[near[0][fill],near[1][fill]]
   # unseen back and unobserved side material explicitly inferred, smooth neutral hue
  else:
   out=np.zeros((1400,2400,3),float);out[gy,gx]=default;out[gy[ids],gx[ids]]=col;mask=np.zeros((1400,2400),bool);mask[gy[ids],gx[ids]]=count>0
   dist,near=distance_transform_edt(~mask,return_indices=True);fill=(~mask)&(label>0)&(dist<=45);out[fill]=out[near[0][fill],near[1][fill]]
   edge=(label==0)&(dist<=3);out[edge]=out[near[0][edge],near[1][edge]]
  cv2.imwrite(str(O/f'east-{mode}-{name}-masked-atlas-private.png'),np.uint8(np.clip(out,0,255)))
  reports.append({'mode':mode,'landmark':name,'geometryTexels':len(points),'cameraFacingPotentialTexels':len(ids),'sourceObservedTexels':int(mask.sum()),'twoSourceSupportedTexels':int((count>=2).sum()),'boundedCompletionTexels':int(fill.sum()),'sourceDetails':stats})
(O/'east-mode-landmark-masked-atlas-public.json').write_text(json.dumps({'limits':'Mode-specific actual photo RGB transferred using corrected camera crop and selected fixed geometry. Old exact-depth gate relaxed only on these surfaces, strong nearer occlusions rejected where reliable; unseen color explicitly inferred. Mode source photos are prior training data. New actual comparisons pending.','atlases':reports},indent=2))
for q in reports:print(q['mode'],q['landmark'],q['geometryTexels'],q['sourceObservedTexels'],q['twoSourceSupportedTexels'])
