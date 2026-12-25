"""Reference-only semantic sky and building ROI, frozen before comparing.
Report cap as candidate unless both holdouts improve sky without clear loss."""
from pathlib import Path
from PIL import Image
import numpy as np,json
from scipy.ndimage import map_coordinates,binary_erosion
p=Path('quality-pilot-387');d=p/'west-route-cap-846-actual';poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};rows=[]
for c in json.load(open(d/'cases-private.json')):
 q=poses[c['sourceId']];a=np.array(c['R']);W=H=512;f=.5/np.tan(np.deg2rad(c['fov']/2));x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);v=np.stack([(x/W-.5)/f,(y/H-.5)/f,np.ones((H,W))],-1);v/=np.linalg.norm(v,axis=-1,keepdims=True);r=v@a@np.array(q['rotationCameraToWorld']);u=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);vv=.5-np.arcsin(np.clip(r[...,1],-1,1))/np.pi
 fpath=Path('native-route-holdout')/(q['id']+'.jpg')
 if not fpath.exists():fpath=Path('capture/holdout')/(q['id']+'-rgb.webp')
 im=np.asarray(Image.open(fpath).convert('RGB'));h,w=im.shape[:2];coords=[np.clip(vv*h-.5,0,h-1),np.mod(u*w-.5,w)]
 ref=np.stack([map_coordinates(im[...,k],coords,order=1,mode='wrap') for k in range(3)],-1);Image.fromarray(ref.astype('u1')).save(d/(c['key']+'-reference-private.png'));L=np.array(Image.open(Path('capture/holdout')/(q['id']+'-labels.png')));lab=L[np.clip((vv*L.shape[0]).astype(int),0,L.shape[0]-1),(u*L.shape[1]).astype(int)%L.shape[1]]
 sky=binary_erosion(lab==10,iterations=2);building=binary_erosion(lab==2,iterations=2);band=(y>100)&(y<370)
 row={'key':c['key'],'roofBandSkyPixels':int((sky&band).sum()),'roofBandBuildingPixels':int((building&band).sum())}
 for k in ['base','cap']:
  a=np.asarray(Image.open(d/(c['key']+'-'+k+'-oidn.png')).convert('RGB')).astype('f')/255;err=np.abs(a-ref.astype('f')/255)
  for name,mask in [('sky',sky&band),('building',building&band)]:row[k+name]=float(err[mask].mean()) if mask.sum() else None
  row[k+'whole']=float(err.mean())
 rows.append(row)
rep={'rows':rows,'limits':'Two predeclared station holdouts and semantic sky/building masks; geometry derived only from frozen training rays. No exact measured height claimed.'};(d/'evaluation-public.json').write_text(json.dumps(rep,indent=2));print(rep)
