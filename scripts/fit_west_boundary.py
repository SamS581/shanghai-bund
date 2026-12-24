"""Training-only coarse stereo measurements for the west hedge/seat and lower street.
The profile is an estimate, never surveyed geometry."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import median_filter
P=Path('capture');m=json.load(open('release230/Full-scene/scene-manifest.json'));poses=json.load(open(P/'poses.json'))['poses'];track=np.array(sorted(m['splat']['routePointsM'],key=lambda x:x[2]));g=m['pavement']
def gy(x,z):
 A,B,C=g['planeYXZ'];y=A*x+B*z+C
 for b in g.get('planeBands',[]):
  A,B,C=b['planeYXZ'];l,h=b['blendZ'];w=np.clip((z-l)/(h-l),0,1);w=w*w*(3-2*w);y=y*(1-w)+w*(A*x+B*z+C)
 return y
def ray_grid(w,h,index):
 v=(index//w+.5)/h;u=(index%w+.5)/w;az=u*2*np.pi;el=(.5-v)*np.pi
 return np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1).astype(np.float32)
arrays=[]
for i,q in enumerate(poses):
 if q['role']!='train':continue
 id=q['id'];d=np.load(P/'depth'/f'{id}.npz');h,w=d['shape'];ix=d['index'];dd=d['depth'];agree=d['agree'];la=np.asarray(Image.open(P/'train'/f'{id}-labels.png').resize((w,h),Image.Resampling.NEAREST)).ravel()[ix]
 world=np.array(q['cameraLocalM'])+(ray_grid(w,h,ix)@np.array(q['rotationCameraToWorld']).T)*dd[:,None]
 x,y,z=world.T;dx=x-np.interp(z,track[:,2],track[:,0]);height=y-gy(x,z)
 k=(dd<100)&(dx<-2)&(dx>-70)&(height>-10)&(height<75)&np.isin(la,[0,1,2,3,4,5,6,7,8,9]);rgb=np.asarray(Image.open(P/'train'/f'{id}-rgb.webp').resize((w,h),Image.Resampling.BOX)).reshape(-1,3)[ix]
 arrays.append(np.column_stack([world[k],dx[k],height[k],la[k],i*np.ones(k.sum()),agree[k],rgb[k]]).astype(np.float32))
a=np.concatenate(arrays);np.save('west-static-samples.npy',a);print('samples',len(a))
nodes=[]
for z in np.arange(track[0,2],track[-1,2]+2,4):
 local=a[(abs(a[:,2]-z)<4)&(a[:,3]<-3.5)&(a[:,3]>-20)]
 low=local[np.isin(local[:,5],[3,8,9])&(local[:,4]>.12)&(local[:,4]<1.4)]
 if len(low)<25:continue
 bins=[]
 for dx in np.arange(-4,-20,-.45):
  k=low[abs(low[:,3]-dx)<.45]
  if len(k)>=20 and len(np.unique(k[:,6]))>=3:bins.append((dx,k))
 if not bins:continue
 peak=max(len(k) for dx,k in bins);cand=next(k for dx,k in bins if len(k)>=.25*peak)
 offset=float(np.median(cand[:,3]));top=float(np.clip(np.percentile(cand[:,4],80),.35,1.1))
 ground=local[np.isin(local[:,5],[0,1])&(local[:,3]<offset-3)&(local[:,4]<-.15)&(local[:,4]>-6)]
 drop=float(np.clip(-np.median(ground[:,4]),.6,3.8)) if len(ground)>30 else 1.3
 nodes.append(dict(zM=float(z),offsetM=offset,topHeightM=top,dropM=drop,support=int(len(cand)),views=int(len(np.unique(cand[:,6]))),lowerGroundSamples=int(len(ground))))
# Interpolated profile is conservative and reported; no extrapolation as measured.
for i,n in enumerate(nodes):
 near=[q for q in nodes if abs(q['zM']-n['zM'])<=8]
 for key in ('offsetM','topHeightM','dropM'):n['smooth'+key[0].upper()+key[1:]]=float(np.median([q[key] for q in near]))
r={'source':'andreymaznyak / Mapillary CC BY-SA 4.0, train-only stereo','nodes':nodes,'sampleCount':len(a),'limits':'Low wall and vegetation support estimate of hedge edge; profile, rear grade and seat treatment inferred. No measurements from heldout photos.'};json.dump(r,open('west-border-profile.json','w'),indent=2)
print('nodes',len(nodes),'median offset',np.median([n['offsetM'] for n in nodes]),'median height',np.median([n['topHeightM'] for n in nodes]),'median drop',np.median([n['dropM'] for n in nodes]));print(nodes[::15])
