import numpy as np,json
from pathlib import Path
from PIL import Image
root=Path('capture');poses=json.load(open(root/'poses.json'))['poses'];m=json.load(open('release230/Full-scene/scene-manifest.json'));path=np.array(sorted(m['splat']['routePointsM'],key=lambda x:x[2]));g=m['pavement']
def gy(x,z):
 A,B,C=g['planeYXZ'];y=A*x+B*z+C
 for b in g.get('planeBands',[]):
  A,B,C=b['planeYXZ'];l,h=b['blendZ'];t=np.clip((z-l)/(h-l),0,1);t=t*t*(3-2*t);y=y*(1-t)+(A*x+B*z+C)*t
 return y
all=[]
for i,q in enumerate(poses):
 if q['role']!='train':continue
 id=q['id'];d=np.load(root/'depth'/f'{id}.npz');h,w=d['shape'];ix=d['index'];az=(ix%w+.5)/w*2*np.pi;el=(.5-(ix//w+.5)/h)*np.pi
 ray=np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1);world=np.asarray(q['cameraLocalM'])+(ray@np.asarray(q['rotationCameraToWorld']).T)*d['depth'][:,None];lab=np.array(Image.open(root/'train'/f'{id}-labels.png').resize((w,h),Image.Resampling.NEAREST)).ravel()[ix];x,y,z=world.T;cx=np.interp(z,path[:,2],path[:,0]);e=y-gy(x,z);keep=(d['depth']<280)&(x<cx-5)&(lab==2)&(e>1)&(e<130)
 all.append(np.column_stack([world[keep],x[keep]-cx[keep],e[keep],lab[keep],np.full(keep.sum(),i),d['agree'][keep]]).astype(np.float32))
A=np.concatenate(all);np.save('historic-static-cloud.npy',A);print(len(A),flush=True)
