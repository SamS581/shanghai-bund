"""Geometry-reserved source overlay of physical dark slab row candidates;
not an actual render. Colors are masks projected from metric fixed ground."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/day-coverage-1342/sfm-1349';o=d/'native-joints-1381/rectangle-fit-1382';J=json.load(open(o/'phase-poses-1384-private.json'))['poses'];R=json.load(open(o/'native-stripe-1389-public.json'));G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];theta=R['orientationRadians'];prior=next(q for q in json.load(open(p/'paving-patterns.json'))['tiles'] if q['tile']=='tile-08');step=.035;x0,z0,x1,z1=R['boundsXZ'];X,Z=np.meshgrid(np.arange(x0+step/2,x1,step),np.arange(z0+step/2,z1,step));cv2.setNumThreads(1)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
P=np.stack([X,gy(X,Z),Z],-1);V=-np.sin(theta)*X+np.cos(theta)*Z;old=abs(((Z-prior['slopeDzDx']*X)/prior['pitchM']-prior['phaseCenter']+.5)%1-.5)<prior['bandWidthFraction']*.5;new=np.zeros(X.shape,bool)
for b in R['physicalSlabRows']:
 if b['selectedDark']:new|=(V>=b['startVM'])&(V<b['endVM'])
proof=Image.new('RGB',(1536,4*410),'#222');dr=ImageDraw.Draw(proof)
for i,q in enumerate(R['cameraReserveMetrics']):
 name=q['name'];s=J[name];im=np.asarray(Image.open(d/'images'/name).convert('RGB').resize((768,576)));h,w=im.shape[:2];mask=np.asarray(Image.open(d/'ground-masks-1356'/(name+'.png')).convert('L').resize((w,h),Image.Resampling.NEAREST))>0;P0=(P-np.array(s['C']))@np.array(s['R']).T;z=P0[...,2];f=P0[...,:2]/np.maximum(z[...,None],.05);r2=(f*f).sum(-1);k1,k2=s['radial'];f*=1+k1*r2[...,None]+k2*r2[...,None]**2;fx,fy,cx,cy=np.array(s['Knormalized'])*[w,h,w,h];u=np.rint(f[...,0]*fx+cx).astype('i4');v=np.rint(f[...,1]*fy+cy).astype('i4');ok=(z>1.8)&(z<14)&(u>=1)&(u<w-1)&(v>=1)&(v<h-1);u=np.clip(u,0,w-1);v=np.clip(v,0,h-1);ok&=mask[v,u]
 ims=[im]
 for q0,col in [(old,[255,90,20]),(new,[30,235,110])]:
  M=np.zeros((h,w),'u1');M[v[ok&q0],u[ok&q0]]=255;M=cv2.dilate(M,np.ones((3,3),'u1'))>0;M&=mask;I=im.copy();I[M]=np.uint8(.58*I[M]+.42*np.array(col));ims.append(I)
 for j,(I,lab) in enumerate(zip(ims,['source reserve','old periodic prediction','new slab-row prediction'])):
  a=Image.fromarray(I);a.thumbnail((512,384));proof.paste(a,(512*j,410*i));dr.text((512*j+3,410*i+387),name+' '+lab,fill='white')
proof.save(o/'slab-stripes-1391-private.jpg',quality=94)
