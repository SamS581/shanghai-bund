"""2026 source-conditioned local multiview reconstruction of the real
central Lujiazui island installation. Entire reserved cameras are never
used in sweep; separate reverse depth evidence is required. Illumination
and vegetation are non-Lambertian, so measured samples remain candidate
geometry, not exact object survey or a day-albedo reconstruction."""
import json,time,math
from pathlib import Path
import numpy as np,cv2
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'ring-island-stereo-1554';D.mkdir(exist_ok=True)
g=json.load(open(P/'ring-road-geometry-1545/mapped-roundabout-1545-public.json'));XY=np.array(g['centerXZ']);RR=g['radiusM'];base=-3.43
r=json.load(open(P/'pearl-ring-physical-1523/ring-physical-1523-public.json'));RC=np.array(r['centerXZ']);poses=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));files={f.stem:f for folder in(P/'original-panoramas-1497',P/'original-panoramas-1504')for f in folder.glob('*.jpg')}
cam=[q for q in poses if q['sequence']=='r2KyS04ZVvRltxAJsOonIe' and q['id'] in files and q['role']=='train-candidate' and abs(np.linalg.norm(np.array(q['candidateCameraLocalM'],float)[[0,2]]-RC)-58.75)<4.25]
# Choose 24 angularly distributed views, without exact duplicates.
a=np.array([[q['candidateCameraLocalM'][0],8.67,q['candidateCameraLocalM'][2]]for q in cam],float)
ang=np.arctan2(a[:,2]-XY[1],a[:,0]-XY[0]);idx=[]
for th in np.linspace(-np.pi,np.pi,24,endpoint=False):
 i=int(np.argmin(abs(np.angle(np.exp(1j*(ang-th))))))
 if i not in idx:idx.append(i)
cam=[cam[i]for i in idx];C=a[idx].astype('f4');Rs=np.array([q['rotationCameraToWorld']for q in cam],'f4')
# Perspective training crop 640x400; horizontal 76deg so all the island
# visible even at the closest cameras.
W,H=640,400;f=W/2/np.tan(np.deg2rad(38));xx,yy=np.meshgrid((np.arange(W,dtype='f4')+.5-W/2)/f,(H/2-np.arange(H,dtype='f4')-.5)/f)
worldR=[];images=[];rays=[];valid=[];grays=[];grad=[];start=time.time()
cv2.setNumThreads(2)
for i,q in enumerate(cam):
 ff=np.array([XY[0],base+2.4,XY[1]],'f4')-C[i];ff/=np.linalg.norm(ff);rt=np.cross(ff,[0.,1.,0.]);rt/=np.linalg.norm(rt);up=np.cross(rt,ff);B=np.stack([rt,up,ff],1).astype('f4');worldR.append(B)
 ray=ff+xx[...,None]*rt+yy[...,None]*up;ray=ray.astype('f4');ray/=np.linalg.norm(ray,axis=-1,keepdims=True);rays.append(ray)
 camRay=ray@Rs[i];src=cv2.imread(str(files[q['id']]),cv2.IMREAD_REDUCED_COLOR_2);h,w=src.shape[:2];u=(np.mod(np.arctan2(camRay[...,0],-camRay[...,2]),2*np.pi)*w/(2*np.pi)-.5).astype('f4');v=((.5-np.arcsin(np.clip(camRay[...,1],-1,1))/np.pi)*h-.5).astype('f4');I=cv2.remap(src,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')/255.;gray=cv2.cvtColor(I,cv2.COLOR_BGR2GRAY)
 images.append(I);grays.append(gray);grad.append(cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)*.125)
 # Determine rays intersecting bounded island volume.
 rayXZ=ray[...,[0,2]];off=C[i,[0,2]]-XY;ta=-np.sum(rayXZ*off,axis=-1)/np.maximum((rayXZ**2).sum(-1),1e-8);near=(off+rayXZ*ta[...,None]);valid.append((np.linalg.norm(near,axis=-1)<RR+1)&(ta>0)&(abs(ray[...,1])<.65))
print('crops',len(cam),round(time.time()-start,1),flush=True)
worldR=np.array(worldR);rays=np.array(rays)
def project(P,j):
 p=(P-C[j])@worldR[j];z=p[...,2];x=(W/2+f*p[...,0]/np.maximum(z,.01)-.5).astype('f4');y=(H/2-f*p[...,1]/np.maximum(z,.01)-.5).astype('f4');return x,y,np.linalg.norm(p,axis=-1)
def nearby(i):
 ds=np.linalg.norm(C-C[i],axis=1);cand=[int(j)for j in np.argsort(ds)if 3.5<ds[j]<26.]
 return cand[:4]
# Use variable per-reference distance range based on distance to island.
depths=[];maps=[];score=[];margin0=[]
for i in range(len(cam)):
 near=nearby(i)
 if len(near)<2:raise RuntimeError('need two reference neighbors')
 d0=np.linalg.norm(C[i]-[XY[0],base+2,XY[1]]);DD=np.arange(max(10.,d0-RR-3),d0+RR+4,.70,dtype='f4');depths.append(DD);volume=np.full((len(DD),H,W),.85,'f4');r0=rays[i]
 for di,dep in enumerate(DD):
  Q=C[i]+r0*dep;mask=valid[i]&(np.linalg.norm(Q[...,[0,2]]-XY,axis=-1)<RR+.4)&(Q[...,1]>base-.35)&(Q[...,1]<base+10.)
  if not mask.any():continue
  cs=[]
  for j in near:
   x,y,_=project(Q,j);G=cv2.remap(grays[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);E=cv2.remap(grad[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);A=cv2.remap(images[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);good=mask&(x>1)&(x<W-2)&(y>1)&(y<H-2)
   val=.62*np.minimum(abs(G-grays[i]),.4)+.34*np.minimum(abs(E-grad[i]),.25)+.55*np.minimum(abs(A-images[i]).mean(-1),.4);n=cv2.boxFilter(good.astype('f4'),-1,(5,5));v=cv2.boxFilter(val*good,-1,(5,5))/np.maximum(n,.01);cs.append(np.where(good&(n>.65),v,.65))
  z=np.sort(np.stack(cs),axis=0);volume[di]=.5*(z[0]+z[1])
 best=volume.argmin(0);cost=np.take_along_axis(volume,best[None],0)[0]
 for off in [-2,-1,0,1,2]:np.put_along_axis(volume,np.clip(best+off,0,len(DD)-1)[None],np.inf,axis=0)
 gap=volume.min(0)-cost;texture=cv2.boxFilter(abs(grad[i]),-1,(5,5));valid0=(cost<.13)&(gap>.010)&(texture>.006)&(best>0)&(best<len(DD)-1);dep=np.where(valid0,DD[best],0).astype('f4');maps.append(dep);score.append(cost);margin0.append(gap);print('sweep',i,len(near),int(valid0.sum()),round(time.time()-start,1),flush=True)
 np.savez_compressed(D/f'raw-{i:02d}-private.npz',depth=dep,cost=cost,margin=gap)
maps=np.asarray(maps);F=[];rows=[];outXYZ=[];outRGB=[];outI=[]
for i,D0 in enumerate(maps):
 P0=C[i]+rays[i]*D0[...,None];votes=np.zeros(D0.shape,'u1')
 for j in nearby(i):
  u,v,target=project(P0,j);D1=cv2.remap(maps[j],u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT);votes+=((D0>0)&(D1>0)&(abs(D1-target)<np.maximum(1.0,.025*target))).astype('u1')
 ok=(D0>0)&(votes>=2);F.append(np.where(ok,D0,0));outXYZ.append(P0[ok]);outRGB.append(images[i][ok][:,::-1]);outI.append(np.full(ok.sum(),i,'i2'));rows.append({'reference':i,'raw':int((D0>0).sum()),'crossSupported':int(ok.sum()),'aboveGround1m':int((ok&(P0[...,1]>base+1)).sum())});print(rows[-1],flush=True)
P0=np.concatenate(outXYZ);rgb=np.concatenate(outRGB);idx=np.concatenate(outI);np.savez_compressed(D/'island-cross-supported-private.npz',xyz=P0,rgb=rgb,reference=idx,depth=np.stack(F),C=C,R=worldR)
(D/'cameras-1554-private.json').write_text(json.dumps(cam,indent=2))
# Fused 0.45m spatial cells require >=2 independently referenced views.
key=np.floor(P0/.45).astype('i4');u,iv,count=np.unique(key,axis=0,return_inverse=True,return_counts=True);sumP=np.stack([np.bincount(iv,weights=P0[:,i])for i in range(3)],1);sumC=np.stack([np.bincount(iv,weights=rgb[:,i])for i in range(3)],1);pair=np.unique(np.c_[iv,idx],axis=0);supports=np.bincount(pair[:,0],minlength=len(u));ok=(supports>=2);xyz=sumP/count[:,None];col=sumC/count[:,None];np.savez_compressed(D/'island-fused-private.npz',xyz=xyz[ok],rgb=col[ok],counts=count[ok],viewSupport=supports[ok])
rep={'referenceCameras':len(cam),'wholeReservedPhotosExcluded':True,'cropResolution':[W,H],'depthStepM':.7,'rawCandidates':int(sum(q['raw']for q in rows)),'crossSupportedSamples':len(P0),'aboveGround1mSamples':int(sum(q['aboveGround1m']for q in rows)),'fusedVoxelsMultipleRef':int(ok.sum()),'fusedAboveGround1m':int((ok&(xyz[:,1]>base+1)).sum()),'heightPercentilesM':np.percentile(xyz[ok,1]-base,[5,25,50,75,95]).tolist() if ok.any()else [],'views':rows,'limits':'2026 night photographs, assumed grade and ring camera height, non-Lambertian illumination, traffic outside island removed by mapped footprint, no survey. Candidate cross-supported color/depth; separate heldout geometry and visual tests required.'}
(D/'island-stereo-1554-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
# Actual source crop plus color depth preview for independent visual inspection.
I=Image.new('RGB',(W*3,(H+25)*2));dr=ImageDraw.Draw(I)
for k,i in enumerate(np.linspace(0,len(cam)-1,3).astype(int)):
 im=(images[i][:,:,::-1]*255).astype('u1');dep=F[i];norm=(np.clip((dep-(np.min(depths[i])))/(np.ptp(depths[i])),0,1)*255).astype('u1');co=cv2.applyColorMap(norm,cv2.COLORMAP_TURBO)[:,:,::-1];co[dep<=0]=0;I.paste(Image.fromarray(im),(k*W,25));I.paste(Image.fromarray(co),(k*W,H+50));dr.text((k*W+5,4),f'Train view {i}: actual source',fill='white');dr.text((k*W+5,H+29),'Cross-supported depth',fill='white')
I.thumbnail((1500,800));I.save(D/'island-depth-preview-private.jpg',quality=92)
