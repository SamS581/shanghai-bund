"""One calibrated real nearby nighttime training photo reprojects the
observable warm vertical edge lighting onto actual separate Hyatt tower
geometry. Other night view retained for actual source comparison; no
invented window identities or photometric intensity claim."""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'night-reference-perspective-eye-calibrations-private.json'));Q=json.load(open(R/'northern-skyline-twin-adjacent-textured-private.json'));row='6';cam=D[row];c=np.array(cam['position']);F=np.array(cam['frame']);f,k=cam['parameters'][-2:];im=np.asarray(Image.open(R/'northern-night-expanded-originals-private/night-original-06.jpg').convert('RGB')).astype(float)/255;H0,W0=im.shape[:2];N,H=384,192;out=[]
# Observed training roof extents and visibility, in calibration 1008x756
# frame. These are source-local appearance-registration marks only.
# Keep private exact pixel marks in a local JSON generated below.
M=json.load(open(R/'hyatt-night-training-appearance-marks-private.json'))
def project(P):
 d=(P-c)@F;uv=d[...,:2]/d[...,2,None];uv*=1+k*np.sum(uv**2,-1,keepdims=True);return np.array([504,378])+uv*np.array([f,-f]),d[...,2]
for q in Q:
 P=np.array(q['baseWithoutClosingVertex']);n=len(P);a=(np.arange(N)+.5)/N*n;lo=np.floor(a).astype(int);t=a-lo;xy=P[lo]*(1-t[:,None])+P[(lo+1)%n]*t[:,None];edge=P[(lo+1)%n]-P[lo];normal=np.c_[edge[:,1],-edge[:,0],np.zeros(N)];normal/=np.linalg.norm(normal,axis=1)[:,None];flip=np.sum(normal[:,:2]*(xy-P.mean(0)),axis=1)<0;normal[flip]*=-1
 v=1-(np.arange(H)+.5)/H;world=np.zeros((H,N,3));world[:,:,:2]=xy;world[:,:,2]=(q['baseHeight']+(q['height']-q['baseHeight'])*v)[:,None];uv,dep=project(world)
 roof=np.c_[P,np.full(len(P),q['height'])];ru,_=project(roof);mn,mx=ru[:,0].min(),ru[:,0].max();top=ru[:,1].min();m=M[str(q['tower'])];left,right,observedTop,bottom=m
 # Register source appearance to the actual existing roof width only within
 # the single training photo. Geometry and independent camera remain fixed.
 u=left+(uv[...,0]-mn)/(mx-mn)*(right-left);y=uv[...,1]+observedTop-top
 ray=c-world;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);facing=(ray*normal[None,:,:]).sum(-1)
 good=(facing>.25)&(u>left+.8)&(u<right-.8)&(y>observedTop+.4)&(y<bottom)&(v[:,None]>.35)&(dep>0)
 px=u*W0/1008;py=y*H0/756;rgb=np.stack([map_coordinates(im[:,:,k],[py,px],order=1,mode='nearest')for k in range(3)],-1)
 # Avoid clipped signs, bright sky and foreground colors; broad real warm
 # illuminated edges remain. Non-observed areas use a dark neutral fallback.
 good &= (rgb.mean(-1)>.055)&(rgb.mean(-1)<.95)
 assert good.sum()>200
 tex=np.broadcast_to([.095,.095,.105],(H,N,3)).copy();tex[good]=rgb[good];file=f"hyatt-night-tower-{q['tower']}-appearance-private.png";Image.fromarray(np.uint8(np.clip(tex*255,0,255))).save(R/file)
 maskfile=f"hyatt-night-tower-{q['tower']}-observed-mask-private.png";Image.fromarray(np.uint8(good)*255).save(R/maskfile)
 q2=dict(tower=q['tower'],file=file,observedMask=maskfile,supportedTexels=int(good.sum()),totalTexels=H*N,coverage=float(good.mean()),visibleMedian=np.median(rgb[good],axis=0).tolist(),limits='One actual night training image, visibly blurred; bounded broad appearance on calibrated source-facing upper walls only. Lower/rear dark inferred, lighting/time not measured.')
 out.append(q2);print(q2,flush=True)
(R/'hyatt-night-facade-appearance-private.json').write_text(json.dumps(out,indent=2))
