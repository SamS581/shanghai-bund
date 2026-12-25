"""Native high-resolution perspective views for direct physical rail profile work."""
import math,numpy as np,json
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
p=Path('quality-pilot-387/stairs-profile-564');p.mkdir(exist_ok=True)
W=1536;f=W/2/math.tan(math.radians(95)/2);c=np.array([math.cos(math.radians(20)),-math.sin(math.radians(20)),0.]);rt=np.array([0.,0.,1.]);R=np.stack([rt,np.cross(c,rt),c]);V,U=np.mgrid[:W,:W];ray=np.stack([(U+.5-W/2)/f,(V+.5-W/2)/f,np.ones_like(U)],-1)@R
poses=json.load(open('capture/poses.json'))['poses'];rows=[]
for target in [-71.84,-68.51,-64.21,-61.62,-58.63,-55.91,-49.73,-46.43]:
 q=min([q for q in poses if q['role']=='train'],key=lambda q:abs(q['cameraLocalM'][2]-target));z=q['cameraLocalM'][2];I=np.array(Image.open(Path('native-route-train')/(q['id']+'.jpg')).convert('RGB'));r=ray@np.array(q['rotationCameraToWorld']);n=np.linalg.norm(r,axis=-1);u=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*I.shape[1]/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(r[...,1]/n,-1,1))/np.pi)*I.shape[0]-.5
 J=np.stack([map_coordinates(I[:,:,k],(v,u),order=1,mode='wrap') for k in range(3)],-1);name=f'{z:.2f}-train';Image.fromarray(J).save(p/(name+'.jpg'),quality=96);rows.append(dict(label=name,C=q['cameraLocalM'],RworldToCamera=R.tolist(),focalPx=f,size=W))
(p/'cases-private.json').write_text(json.dumps(rows,indent=2))
