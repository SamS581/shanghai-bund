"""Anonymous full-route torso-mask occupancy distribution from 144 frozen
training panoramas. Samples are a world lattice, not source people detections,
identities, or tracks. Used only to guide a synthetic crowd's relative density
and clustering, never claim exact head counts."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387');d=p/'route-crowd-990';d.mkdir(exist_ok=True)
env=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
m=json.load(open('release382/Full-scene/scene-manifest.json'));pav=m['pavement']
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
Z=np.arange(env[0,0]+1,env[-1,0]-1,.75);center=np.interp(Z,env[:,0],env[:,1]);off=np.array([-2.8,-1.9,-1.,0.,1.,1.9,2.8]);X=center[:,None]+off
def ground(X,Z):
 Y=pav['planeYXZ'][0]*X+pav['planeYXZ'][1]*Z+pav['planeYXZ'][2]
 for band in pav['planeBands']:
  lo,hi=band['blendZ'];t=np.clip((Z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);a,b,c=band['planeYXZ'];Y=Y*(1-t)+(a*X+b*Z+c)*t
 return Y
Y=ground(X,Z[:,None]);Z0=np.broadcast_to(Z[:,None,None],(len(Z),len(off),3));X0=np.broadcast_to(X[:,:,None],Z0.shape);Y0=Y[:,:,None]+np.array([.65,1.1,1.48])
P=np.stack([X0,Y0,Z0],-1);hits=np.zeros(P.shape[:-1],np.int32);eligible=np.zeros_like(hits);views=np.zeros((len(Z),len(off)),np.int32)
for q in poses:
 C=np.array(q['cameraLocalM']);I=np.flatnonzero(abs(Z-C[2])<24)
 if not len(I):continue
 x=P[I]-C;D=np.linalg.norm(x,axis=-1);r=x@np.asarray(q['rotationCameraToWorld'])
 U=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);V=.5-np.arcsin(np.clip(r[...,1]/np.maximum(D,1e-7),-1,1))/np.pi
 L=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));h,w=L.shape;L0=L[np.clip((V*h).astype(int),0,h-1),(U*w).astype(int)%w]
 ok=(D>4.5)&(D<21)&(X[I,:,None]-center[I,None,None]>=np.interp(Z[I],env[:,0],env[:,2])[:,None,None])&(X[I,:,None]-center[I,None,None]<=np.interp(Z[I],env[:,0],env[:,3])[:,None,None])
 eligible[I]+=ok;hits[I]+=ok&np.isin(L0,[11,12]);views[I]+=np.any(ok,axis=2)
S=hits.sum(-1)/np.maximum(eligible.sum(-1),1);sm=gaussian_filter1d(S,3,axis=0,mode='nearest');sm[views<4]=0
bands=[]
for lo in np.arange(Z[0],Z[-1],20):
 mask=(Z>=lo)&(Z<lo+20);v=sm[mask];w=views[mask]
 bands.append({'startM':float(lo),'endM':float(lo+20),'meanCoverage':float(v.mean()),'leftEdgeMean':float(v[:,:2].mean()),'centerMean':float(v[:,2:5].mean()),'rightEdgeMean':float(v[:,5:].mean()),'sampleCount':int(mask.sum()),'medianEligibleViews':float(np.median(w))})
np.savez_compressed(d/'occupancy-990-private.npz',stations=Z,offsets=off,centerX=center,groundY=Y,rawOccupancy=S,smoothedOccupancy=sm,eligibleViews=views)
report={'trainingCameras':len(poses),'stations':len(Z),'lateralOffsetsM':off.tolist(),'medianEligibleViews':float(np.median(views)),'meanCoverageByOffset':sm.mean(0).tolist(),'bandStatistics':bands,'limits':'Projected anonymous person-class torso occupancy, susceptible to occlusion, camera elevation and semantic label uncertainty; not count, identity, exact attendance, or actual tracked trajectories. Training dusk capture only, alternate times synthetic.'};(d/'route-occupancy-990-public.json').write_text(json.dumps(report,indent=2))
im=np.uint8(np.clip(sm.T/.5,0,1)*255);rgb=np.stack([im,np.uint8(im*.72),np.uint8(255-im)],-1);plot=Image.fromarray(rgb).resize((1280,294),Image.Resampling.NEAREST)
o=Image.new('RGB',(1380,354),'#202020');o.paste(plot,(85,27));dr=ImageDraw.Draw(o);dr.text((85,4),'Relative projected anonymous person-class coverage: blue low, orange high',fill='white')
for i,x in enumerate(off):dr.text((3,27+i*42+10),f'{x:+.1f} m',fill='white')
for z in np.arange(-200,301,50):
 x=85+int((z-Z[0])/(Z[-1]-Z[0])*1280);dr.line((x,321,x,327),fill='white');dr.text((x-10,332),str(z),fill='white')
o.save(d/'occupancy-990-private.jpg',quality=95);print('990',len(poses),len(Z),report['medianEligibleViews'],report['meanCoverageByOffset'])
