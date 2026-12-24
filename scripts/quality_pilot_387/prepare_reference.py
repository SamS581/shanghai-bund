"""Independent entire-panorama withheld references at fixed camera, all compass headings."""
import json, numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
root=Path.cwd();out=root/'quality-pilot-387';p=json.load(open(root/'capture/poses.json'))['poses'];q=min([r for r in p if r['role']=='holdout'],key=lambda r:abs(r['cameraLocalM'][2]-229.18))
assert abs(q['cameraLocalM'][2]-229.18)<.05;I=np.asarray(Image.open(root/'full-originals'/f'{q["id"]}.jpg').convert('RGB'));lab=np.asarray(Image.open(root/'capture/holdout'/f'{q["id"]}-labels.png'))
S=768;fov=82;f=S/2/np.tan(np.radians(fov/2));Y,X=np.mgrid[:S,:S].astype('f4');C=np.array(q['rotationCameraToWorld']);cases=[]
for name,fw in [('west',[-1,-.13,0]),('east',[1,.05,0]),('north',[0,.02,-1]),('south',[0,.02,1])]:
 fw=np.array(fw,dtype='f4');fw/=np.linalg.norm(fw);r=np.cross(fw,[0,1,0]);r/=np.linalg.norm(r);up=np.cross(r,fw);R=np.stack([r,-up,fw]);rays=np.stack([(X+.5-S/2)/f,(Y+.5-S/2)/f,np.ones_like(X)],-1)@R@C;nn=np.linalg.norm(rays,axis=-1)
 u=np.arctan2(rays[...,0],-rays[...,2])%(2*np.pi);v=.5-np.arcsin(np.clip(rays[...,1]/nn,-1,1))/np.pi
 x=u*I.shape[1]/(2*np.pi)-.5;y=v*I.shape[0]-.5
 im=np.stack([map_coordinates(I[...,c],[y,x],order=1,mode='grid-wrap') for c in range(3)],axis=-1).astype('uint8');Image.fromarray(im).save(out/(name+'-reference.png'))
 lx=u*lab.shape[1]/(2*np.pi)-.5;ly=v*lab.shape[0]-.5;L=map_coordinates(lab,[ly,lx],order=0,mode='grid-wrap')
 mask=(L<11)|(L>18);Image.fromarray(np.uint8(mask)*255).save(out/(name+'-static-mask.png'));cases.append({'heading':name,'cameraWorldM':q['cameraLocalM'],'quatWXYZ':Rotation.from_matrix(R).as_quat()[[3,0,1,2]].tolist(),'fov':fov,'resolution':S,'staticFraction':float(mask.mean())})
(out/'reference-cases.json').write_text(json.dumps(cases,indent=2));print(cases)
