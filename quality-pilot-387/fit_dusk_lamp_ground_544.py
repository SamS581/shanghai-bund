"""Estimate relative lamp illumination from actually observed static ground.
Use only training poses, reserved training-camera groups for validation,
and measured stereo depth. No claim of absolute calibrated photometry.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.optimize import least_squares
p=Path('quality-pilot-387');m=json.load(open('release382/Full-scene/scene-manifest.json'));g=m['pavement'];route=np.array(m['splat']['routePointsM']);route=route[np.argsort(route[:,2])]
def ground(x,z):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for q in g['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
lamps=np.array([q['lightPosition'] for q in json.load(open(p/'lamp-emitter-audit-542-private.json'))['rows']]);lamps=lamps[:,[0,2,1]];lamps[:,2]*=-1
poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda x:x['cameraLocalM'][2])
rng=np.random.default_rng(544);obs=[]
for i,q in enumerate(poses):
 id=q['id'];d=np.load(Path('capture/depth')/(id+'.npz'));H,W=d['shape'];z=d['depth'];idx=d['index'];y,x=np.divmod(idx,W);lon=(x+.5)/W*2*np.pi;lat=(.5-(y+.5)/H)*np.pi
 r=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);P=r@np.array(q['rotationCameraToWorld']).T*z[:,None]+np.array(q['cameraLocalM'])
 sel=(d['agree']>=2)&(z<15)&(abs(P[:,1]-ground(P[:,0],P[:,2]))<.1)&(abs(P[:,0]-np.interp(P[:,2],route[:,2],route[:,0]))<4)
 L=np.array(Image.open(Path('capture/train')/(id+'-labels.png')));I=np.array(Image.open(Path('capture/train')/(id+'-rgb.webp')).convert('RGB'))
 l=L[np.minimum((y+.5)/H*L.shape[0],L.shape[0]-1).astype(int),np.minimum((x+.5)/W*L.shape[1],L.shape[1]-1).astype(int)]
 sel&=np.isin(l,[0,1]);j=np.flatnonzero(sel)
 if len(j)<120:continue
 if len(j)>2000:j=rng.choice(j,2000,replace=False)
 P=P[j];RGB=I[np.minimum((y[j]+.5)/H*I.shape[0],I.shape[0]-1).astype(int),np.minimum((x[j]+.5)/W*I.shape[1],I.shape[1]-1).astype(int)]/255.
 neutral=(RGB.max(-1)-RGB.min(-1)<.22)&(RGB.mean(-1)>.12)&(RGB.mean(-1)<.96)
 P=P[neutral];RGB=RGB[neutral]
 if len(P)<80:continue
 v=lamps[None,:,:]-P[:,None,:];D=np.linalg.norm(v,axis=-1);inc=np.maximum(v[:,:,1]/np.maximum(D,.01),0)
 isotropic=(inc/(D**2+.05)).sum(1)
 # downward disk, tilted landward; radiant intensity normalized at same lamp energy
 axis=np.array([-.3,-1.,0]);axis/=np.linalg.norm(axis)
 cos=np.maximum((-v@axis)/np.maximum(D,.01),0)
 directional=(4*cos*inc/(D**2+.05)).sum(1)
 linear=np.where(RGB<=.04045,RGB/12.92,((RGB+.055)/1.055)**2.4)
 Luma=linear@np.array([.2126,.7152,.0722])
 obs.append({'i':i,'z':q['cameraLocalM'][2],'target':np.log(np.maximum(Luma,.003)),'iso':isotropic,'dir':directional,'num':len(Luma)})
# Within-photo centered luminance, removing uncertain camera exposure.
def predicted(ob,k,blend):
 e=(1-blend)*ob['iso']+blend*ob['dir'];q=np.log1p(k*e);return q-np.median(q)
def actual(ob):return ob['target']-np.median(ob['target'])
train=[ob for ob in obs if ob['i']%5!=0];test=[ob for ob in obs if ob['i']%5==0]
r=[]
for blend in [0.,.3,.7,1.]:
 def res(a,group):
  return np.concatenate([(predicted(o,np.exp(a[0]),blend)-actual(o))/np.sqrt(o['num']) for o in group])
 fit=least_squares(lambda a:res(a,train),[2.],bounds=([-8],[10]),loss='soft_l1',f_scale=.012)
 k=float(np.exp(fit.x[0]))
 def score(group):
  return float(np.mean([np.median(abs(predicted(o,k,blend)-actual(o))) for o in group]))
 r.append({'directionalEnergyFraction':blend,'relativeScale':k,'trainingMedianCenteredLogLumaError':score(train),'reservedTrainingCameraMedianCenteredLogLumaError':score(test)})
baseline=float(np.mean([np.median(abs(actual(o))) for o in test]))
rep={'actualTrainingCameraCount':len(train),'reservedTrainingCameraCount':len(test),'staticGroundPointCount':sum(ob['num'] for ob in obs),'flatAmbientReservedError':baseline,'models':r,'limits':'Exposure and reflectance not separately calibrated; assumes median-centered luminance and ignores cast shadows/occluding people. Relative dusk lamp illumination model only. No whole-photo holdouts used, no night photometry claim.'}
(p/'dusk-lamp-ground-fit-544.json').write_text(json.dumps(rep,indent=2));print(rep)
