"""Reproject calibrated south-bound camera views of the actual promenade endpoint and surroundings.
Source camera heights retained; not an eye-height independent metric."""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-forward-source-1868';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));R=D['R'];W,H,F=1100,850,820.;views=[]
for row in [60,63,65,67,71,73,74,75,76,77,78,79,80,81,82,83,84,86,88]:
 c=np.array(D['C'][row]);f=np.array([.57,.025,.82]);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);xx,yy=np.meshgrid(np.arange(W),np.arange(H));ray=f+(xx[...,None]-(W-1)/2)*r/F-(yy[...,None]-(H-1)/2)*u/F;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@R[row];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[row]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=th/(2*np.pi)*ww-.5;y=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(rgb).save(O/f'{row}-source-private.png')
 views.append({'row':row,'C':c.tolist(),'target':(c+25*f).tolist(),'W':W,'H':H,'F':F,'role':'local reserve' if row in [74,76,78,80,82,84] else 'training'})
(O/'forward-cameras-public.json').write_text(json.dumps({'limits':'Calibrated source projections for contextual evidence, not new camera solution. Actual capture heights above revised terrain may differ from walking eye height. Reserve rows 74/76/78/80/82/84 excluded in fitting.','views':views},indent=2))
