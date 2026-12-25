"""Conservative west-facing sky/building ray labels over full captured
route. Frozen training panorama semantics only; no whole-photo holdouts.
Sample world-space directions, not fixed camera yaw. Erode boundaries
and reject source-local color texture for the sky class.
"""
from pathlib import Path
from PIL import Image
from scipy.ndimage import minimum_filter,maximum_filter
import numpy as np,json
p=Path('quality-pilot-387');d=p/'west-route-audit-836';d.mkdir(exist_ok=True)
tr=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];lo=min(q['cameraLocalM'][2] for q in tr);hi=max(q['cameraLocalM'][2] for q in tr)
poses=[]
for z in np.linspace(lo,hi,27):
 q=min(tr,key=lambda q:abs(q['cameraLocalM'][2]-z))
 if q['id'] not in [x['id'] for x in poses]:poses.append(q)
H,W=140,480;theta=np.linspace(np.pi+.025,2*np.pi-.025,W);phi=np.linspace(np.deg2rad(2.5),np.deg2rad(50),H);T,P=np.meshgrid(theta,phi)
# World coordinates X east, Y up, Z route north. Only west semicircle.
ray=np.stack([np.sin(T)*np.cos(P),np.sin(P),-np.cos(T)*np.cos(P)],-1).astype('f4')
S=[];B=[];rows=[]
for q in poses:
 C=np.array(q['cameraLocalM']);R=np.array(q['rotationCameraToWorld']);Q=ray@R;u=np.arctan2(Q[...,0],-Q[...,2])%(2*np.pi)/(2*np.pi);v=.5-np.arcsin(np.clip(Q[...,1],-1,1))/np.pi
 L=np.array(Image.open(Path('capture/train')/(q['id']+'-labels.png')));h,w=L.shape
 # Erase at least 4 px at panorama labels' native source resolution;
 # wrong semantic edge pixels and fine foliage silhouettes are excluded.
 sky=minimum_filter((L==10).astype('u1'),size=9,mode=('nearest','wrap'))>0
 build=minimum_filter((L==2).astype('u1'),size=7,mode=('nearest','wrap'))>0
 y=np.clip((v*h).astype(int),0,h-1);x=(u*w).astype(int)%w
 I=np.array(Image.open(Path('capture/train')/(q['id']+'-rgb.webp')).convert('RGB'))
 # Restrict to locally smooth RGB (source sky) so building patches leaking
 # into coarse segmentation have less influence.
 V=I.astype('f4')@np.array([.2126,.7152,.0722],dtype='f4');rng=maximum_filter(V,size=5,mode=('nearest','wrap'))-minimum_filter(V,size=5,mode=('nearest','wrap'))
 yy=np.clip((v*I.shape[0]).astype(int),0,I.shape[0]-1);xx=(u*I.shape[1]).astype(int)%I.shape[1]
 a=sky[y,x]&(rng[yy,xx]<16);b=build[y,x]
 S.append(a);B.append(b);rows.append({'id':q['id'],'C':C.tolist(),'stationM':float(C[2]),'skyRays':int(a.sum()),'buildingRays':int(b.sum())})
np.savez_compressed(d/'rays-836-private.npz',worldRays=ray,sky=np.array(S),building=np.array(B))
r={'trainingCameras':len(poses),'stations':rows,'skyRays':int(np.sum(S)),'buildingRays':int(np.sum(B)),'directionGrid':[H,W],'limits':'Frozen source training labels eroded, locally smooth sky only; theoretical sky/geometry contradiction audit. Not proof of any exact building shape, no holdouts read.'}
(d/'rays-836-private.json').write_text(json.dumps(r,indent=2));(d/'rays-836-public.json').write_text(json.dumps({k:v for k,v in r.items() if k!='stations'},indent=2));print('836',r['trainingCameras'],r['skyRays'],r['buildingRays'],flush=True)
