"""Observed dusk material on the solid north staircase, training-only.
Geometry remains the measured-light anchored 824 reconstruction. Reject
people/vegetation/sky and occluded or depth-inconsistent views. Retain one
native photo per planar tread/riser, corroborated by another view.
Unobserved surfaces retain physical granite rather than invented imagery.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates, minimum_filter, gaussian_filter
p=Path('quality-pilot-387');d=p/'north-stair-surfaces-832';d.mkdir(exist_ok=True)
T=json.load(open(p/'north-plaza-817/tracks-818-private.json'));P=np.array([q['worldM'] for q in T[:3]])
O=P[0,[0,2]];E=P[-1,[0,2]]-O;E/=np.linalg.norm(E);N=np.array([-E[1],E[0]])
e=(P[:,[0,2]]-O)@E;pitch=e[-1]/4;rise=(P[0,1]-P[-1,1])/4
first=-pitch;deck=P[0,1]+1.5*rise;nmin=-26.4;nmax=7.35
# Use only known train cameras; source holdout never read.
tr=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
poses=[]
for z in [-201.7,-198.5,-192.5,-189,-185.5,-182]:
 q=min(tr,key=lambda q:abs(q['cameraLocalM'][2]-z))
 if q['id'] not in [v['id'] for v in poses]:poses.append(q)
def surface(k,kind,a0,a1,y0,y1):
 W=round((nmax-nmin)*48);H=max(10,round((a1-a0 if kind=='horizontal' else y1-y0)*72))
 if k=='deck':H=round((a1-a0)*30);W=round((nmax-nmin)*32)
 U,V=np.meshgrid(np.linspace(nmin,nmax,W),np.linspace(a1,a0,H) if kind=='horizontal' else np.linspace(y1,y0,H))
 a=V if kind=='horizontal' else np.full((H,W),a0)
 h=np.full((H,W),y0) if kind=='horizontal' else V
 xz=O+E*a[:,:,None]+N*U[:,:,None];X=np.stack([xz[:,:,0],h,xz[:,:,1]],-1).astype('f4')
 normal=np.array([0.,1.,0.]) if kind=='horizontal' else np.array([E[0],0,E[1]])
 return dict(name=k,kind=kind,a0=float(a0),a1=float(a1),y0=float(y0),y1=float(y1),n0=nmin,n1=nmax,X=X,normal=normal,colors=[],weights=[],depthok=[])
surfaces=[surface('deck','horizontal',-24.5,first,deck,deck)]
for i in range(7):
 a=first+i*pitch;top=deck-i*rise;low=top-rise
 surfaces.append(surface('riser%02d'%i,'vertical',a+.018,a+.018,low,top))
 if i<6:surfaces.append(surface('tread%02d'%i,'horizontal',a+.018,a+pitch-.018,low,low))
for q in poses:
 sid=q['id'];C=np.array(q['cameraLocalM']);R=np.array(q['rotationCameraToWorld'])
 im=Image.open(Path('native-route-train')/(sid+'.jpg')).convert('RGB');im.thumbnail((4800,2400));im=np.array(im);H,W=im.shape[:2]
 L=np.array(Image.open(Path('capture/train')/(sid+'-labels.png')))
 # Erode label0: no moving people, vegetation, sky, building, or vehicles.
 B=minimum_filter((L==0).astype('u1'),size=3,mode='nearest')
 z=np.load(Path('capture/depth')/(sid+'.npz'));h,w=z['shape'];D=np.full(h*w,np.inf,'f4');D[z['index']]=z['depth'];D=D.reshape(h,w)
 # 3x3 minimum is a conservative free-space blocker; sparse direct depth
 # may vary between tread edge and riser, so gate at metric tolerance.
 near=minimum_filter(D,size=3,mode='nearest')
 for a in surfaces:
  rel=a['X']-C;Y=rel@R;dist=np.linalg.norm(Y,axis=-1);u=np.mod(np.arctan2(Y[...,0],-Y[...,2])/(2*np.pi),1);v=.5-np.arcsin(np.clip(Y[...,1]/np.maximum(dist,1e-3),-1,1))/np.pi
  facing=(-rel*a['normal']).sum(-1)/np.maximum(dist,1e-3)
  lab=B[np.clip((v*L.shape[0]).astype(int),0,L.shape[0]-1),(u*L.shape[1]).astype(int)%L.shape[1]]>0
  vi=np.clip((v*h).astype(int),0,h-1);ui=(u*w).astype(int)%w;dep=near[vi,ui];direct=D[vi,ui]
  # Conservative near occlusion; guard/step may self-occlude at a distance.
  gate=lab&(facing>.10)&(dist<40)&(~np.isfinite(dep)|(dep>dist-.55))
  good=gate&np.isfinite(direct)&(abs(direct-dist)<.40)
  coords=[np.clip(v*H-.5,0,H-1),(u*W-.5)%W]
  color=np.stack([map_coordinates(im[:,:,j],coords,order=1,mode='wrap') for j in range(3)],-1).astype('u1')
  wgt=np.where(gate,(np.maximum(facing,0)**1.2)/np.maximum(dist,1)*(1+.6*good),0).astype('f4')
  a['colors'].append(color);a['weights'].append(wgt);a['depthok'].append(good)
 print('832 train',sid,flush=True)
out=[]
for a in surfaces:
 C=np.stack(a.pop('colors'));W=np.stack(a.pop('weights'));direct=np.stack(a.pop('depthok'));M=W>0;RGB=C.astype('f4')/255.
 with np.errstate(all='ignore'):med=np.nanmedian(np.where(M[...,None],RGB,np.nan),axis=0)
 D=np.mean(abs(RGB-med[None]),axis=-1);agree=M&(D<.10);count=agree.sum(0);depthCount=(agree&direct).sum(0)
 score=np.where(agree,W*np.exp(-np.nan_to_num(D,nan=100)/.055),0);best=int(np.argmax(score.reshape(len(poses),-1).sum(1)));rgb=C[best]
 strict=(count>=2)&(depthCount>=1)&agree[best]
 # Feather only over near-neighbour pixels, not extrapolated to blank areas.
 alpha=gaussian_filter(strict.astype('f4'),.8);rgba=np.dstack((rgb,np.uint8(alpha*255)))
 fp=d/(a['name']+'-rgba.png');Image.fromarray(rgba).save(fp)
 rec={k:v for k,v in a.items() if k not in ['X','normal']};rec.update(texture=str(fp),chosenTrainingSource=poses[best]['id'],strictCorroboratedPixels=int(strict.sum()),featheredAlphaPixels=int((alpha>.05).sum()),eligibleTexels=int(strict.size),medianSelectedSRGB=[float(x) for x in np.median(rgb[strict],axis=0)/255] if strict.any() else None);out.append(rec)
 print(rec['name'],rec['strictCorroboratedPixels'],rec['eligibleTexels'],rec['medianSelectedSRGB'])
r={'source':'Authorized Mapillary native training photos, CC BY-SA 4.0; train-only, no owner or holdout color.','sourceCount':len(poses),'axisOrigin':O.tolist(),'axisE':E.tolist(),'axisN':N.tolist(),'pitchM':float(pitch),'riseM':float(rise),'faces':out,'limits':'One source chosen per planar face; 2+ corroborated semantic static pavement views and one depth-confirmed source per strict texel. Dusk radiance only. Unobserved portions retain physical granite. Surface geometry, exact luminosity and extent are approximate.'}
(d/'bake-832-private.json').write_text(json.dumps(r,indent=2));(d/'bake-832-public.json').write_text(json.dumps({'sourceCount':len(poses),'strictPixels':sum(x['strictCorroboratedPixels'] for x in out),'faces':[{k:q[k] for k in ['name','strictCorroboratedPixels','featheredAlphaPixels','eligibleTexels','medianSelectedSRGB']} for q in out],'source':r['source'],'limits':r['limits']},indent=2))
