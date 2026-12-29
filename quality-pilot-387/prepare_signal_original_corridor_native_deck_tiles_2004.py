"""Bake native-resolution 2cm regional stone textures on measured deck
surfaces. Frozen training panoramas only; every archive's manifest/role
must match the verified source set. Split at exact mesh section boundaries
so each tile stays <=1024px and Cycles texture limit does not blur it.
Low-resolution labels and source depth gate static, unoccluded samples.
Use one mutually agreeing actual native view per texel, not average blur."""
import json,zipfile,io,numpy as np,cv2,sys,warnings
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from PIL import Image
cv2.setNumThreads(1)
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');base=Path('restore/native-route');region=sys.argv[1] if len(sys.argv)>1 else 'fourth';assert region in ('third','fourth','fifth','sixth');stem=f'original-corridor-{region}'
verified=json.load(open(R/'original-corridor-native-source-verified-private.json'));assert verified['manifestsMatch'] and verified['roleDisjoint'] and verified['trainingCount']==144
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C=np.array([q['cameraLocalM']for q in poses]);cs=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,[0,2]],axis=0),axis=-1))]
native={}
for file in sorted(base.glob('*train*.zip')):
 z=zipfile.ZipFile(file);m=json.loads(z.read('manifest.json'));assert m['role']=='train'
 for q in m['images']:
  assert q['role']=='train';native[str(q['id'])]=z
assert set(native)=={str(q['id']) for q in poses if q['role']=='train'}
D=json.load(open(R/f'{stem}-refined-deck-private.json'));V=np.array(D['vertices']).reshape(-1,31,3);ss=np.linspace(D['stationStart'],D['stationEnd'],len(V));interp=RegularGridInterpolator((ss,np.linspace(0,1,31)),V,bounds_error=False,fill_value=None);span=np.linalg.norm(V[:,-1,:2]-V[:,0,:2],axis=1)
ny=720;ys=(np.arange(ny,dtype=np.float32)+.5)/ny;out=[]
# Break at exact geometry mesh cross sections, <=19.4m / .02m = 970px.
step=max(1,int(np.floor(19.2/(ss[1]-ss[0]))));bounds=list(range(0,len(ss)-1,step))+[len(ss)-1]
ids=[i for i,q in enumerate(poses)if q['role']=='train' and ss[0]-27<=cs[i]<=ss[-1]+27]
for tile,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
 s0,s1=ss[a],ss[b];nx=int(np.ceil((s1-s0)/.020));assert nx<=1024
 xs=s0+(np.arange(nx)+.5)/nx*(s1-s0);S,Y=np.meshgrid(xs,ys);Wb=interp(np.stack([S,Y],-1)).astype(np.float32);W=Wb[..., [0,2,1]]*[1,1,-1];near=sorted(ids,key=lambda i:abs(cs[i]-(s0+s1)*.5))[:14]
 colors=[];gates=[];distance=[]
 for j in near:
  q=poses[j];id=str(q['id']);assert q['role']=='train' and id in native
  # Native image stays BGR uint8; no 350MB float panoramic copy.
  bgr=cv2.imdecode(np.frombuffer(native[id].read(id+'.jpg'),dtype=np.uint8),cv2.IMREAD_COLOR);assert bgr.shape[:2]==(3840,7680)
  lab=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));dd=np.load(io.BytesIO(Z.read(f'depth/{id}.npz')));dh,dw=map(int,dd['shape']);dep=np.full(dh*dw,np.nan,np.float32);ii=dd['agree']>=2;dep[dd['index'][ii]]=dd['depth'][ii];dep=dep.reshape(dh,dw)
  ray=W-np.asarray(q['cameraLocalM'],np.float32);dist=np.linalg.norm(ray,axis=-1).astype(np.float32);ray/=dist[...,None].clip(1e-6);local=ray@np.asarray(q['rotationCameraToWorld'],np.float32);u=np.arctan2(-local[...,0],local[...,2])/(2*np.pi)+.5;v=.5-np.arcsin(np.clip(local[...,1],-1,1))/np.pi
  x=(u*7680-.5).astype(np.float32);y=np.clip(v*3840-.5,0,3839).astype(np.float32);col=cv2.remap(bgr,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].copy();del bgr
  lh,lw=lab.shape;sem=lab[np.clip((v*lh).astype(int),0,lh-1),np.minimum((u%1*lw).astype(int),lw-1)];d0=dep[np.clip((v*dh).astype(int),0,dh-1),np.minimum((u%1*dw).astype(int),dw-1)];occ=np.isfinite(d0)&(d0<dist-.65);lum=col.mean(-1);chrom=col.max(-1)-col.min(-1);ok=(dist>2.5)&(dist<29)&(ray[...,1]<-.12)&np.isin(sem,(0,1))&~occ&(lum>.17*255)&(lum<.87*255)&(chrom<.22*255)
  colors.append(col);gates.append(ok);distance.append(dist)
 T=np.stack(colors);Q=np.stack(gates);D0=np.stack(distance);tex=np.zeros((ny,nx,3),np.uint8);mask=np.zeros((ny,nx),bool)
 # Only one actual photo selected after >=3 agreeing source views;
 # use robust median for consistency, not for averaging texture detail.
 for l in range(0,nx,96):
  rr=min(l+96,nx);a0=T[:,:,l:rr].astype(np.float32)/255;q0=Q[:,:,l:rr];d0=D0[:,:,l:rr]
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');med=np.nanmedian(np.where(q0[...,None],a0,np.nan),axis=0)
  diff=np.mean(abs(a0-med),-1);ok=q0&(diff<.055);good=ok.sum(0)>=3;nearest=np.argmin(np.where(ok,d0+30*diff,np.inf),axis=0);best=np.take_along_axis(T[:,:,l:rr],nearest[None,...,None],axis=0)[0];tex[:,l:rr]=best;mask[:,l:rr]=good
 fallback=np.median(tex[mask],axis=0) if mask.any() else np.array([112,106,95]);tex[~mask]=fallback;soft=gaussian_filter(mask.astype(np.float32),1.0)*mask
 Image.fromarray(tex).save(R/f'{stem}-native-tile-{tile}-atlas-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(soft*255)).save(R/f'{stem}-native-tile-{tile}-mask-private.png')
 area=float(np.sum(mask.mean(0)*np.interp(xs,ss,span))*(s1-s0)/nx)
 rec=dict(index=tile,sectionStart=a,sectionEnd=b,stationStart=float(s0),stationEnd=float(s1),uStart=float((s0-ss[0])/(ss[-1]-ss[0])),uEnd=float((s1-ss[0])/(ss[-1]-ss[0])),texturePixels=[nx,ny],supportedTexels=int(mask.sum()),supportedFraction=float(mask.mean()),supportedAreaM2=area,sourceTrainingViews=len(near));out.append(rec);print(rec,flush=True)
 del T,Q,D0,colors,gates,distance
report=dict(region=region,tileCount=len(out),tiles=out,sourceResolution=[7680,3840],nominalLongitudinalTexelM=.02,sourceSupportedAreaM2=sum(x['supportedAreaM2']for x in out),supportedTexels=sum(x['supportedTexels']for x in out),limits='Native training source photo colors on preexisting measured deck, unknowns preserved by mask. Cross-view agreement and depth gate from frozen prepared source. No whole-photo reserve enters training.')
(R/f'{stem}-native-deck-tile-metrics-private.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items()if k!='tiles'},flush=True)
