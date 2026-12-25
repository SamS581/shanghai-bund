"""Evaluate pre-existing whole-photo holdouts in fixed semantic sky region.
Never use candidate render to define the ROI or fit its building height."""
from pathlib import Path
from PIL import Image
import numpy as np,json
from scipy.ndimage import binary_erosion
p=Path('quality-pilot-387/russo-797-actual');M={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};rows=[]
for q in json.load(open(p/'cases-private.json')):
 key=q['key'];W=H=q['imageSize'][0];f=.5/np.tan(np.deg2rad(q['fov']/2));x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);ray=np.stack([(x/W-.5)/f,(y/H-.5)/f,np.ones((H,W))],-1);ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
 r=ray@np.array(q['rotationWorldToCamera'])@np.array(M[q['sourceId']]['rotationCameraToWorld']);u=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(r[...,1],-1,1))/np.pi;L=np.array(Image.open(Path('capture/holdout')/(q['sourceId']+'-labels.png')));L=L[np.clip((v*L.shape[0]).astype(int),0,L.shape[0]-1),(u*L.shape[1]).astype(int)%L.shape[1]];sky=binary_erosion(L==10,iterations=2);band=(y>100)&(y<260);ROI=sky&band
 a=np.array(Image.open(p/(key+'-ref-private.png')).convert('RGB'),dtype=float)/255
 r0={'case':key,'skyPixels':int(sky.sum()),'roofBandSkyPixels':int(ROI.sum())}
 for kind in ['baseline','roof809']:
  im=np.array(Image.open(p/kind/(key+'-oidn.png')).convert('RGB'),dtype=float)/255;err=np.abs(a-im)
  r0[kind+'Sky']=float(err[sky].mean());r0[kind+'RoofBandSky']=float(err[ROI].mean());r0[kind+'Whole']=float(err.mean())
 rows.append(r0);Image.fromarray(ROI.astype('u1')*255).save(p/(key+'-roof809-sky-mask-private.png'))
r={'rows':rows,'limits':'Two previously frozen whole-photo holdouts, semantic sky mask and fixed 100–260 pixel roof band. Geometry correction fit only training sky rays. Other false towers and historic roof details remain.'}
(p/'evaluation-809-public.json').write_text(json.dumps(r,indent=2));print(r)
