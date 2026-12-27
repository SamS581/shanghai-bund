"""Wide calibrated reference images of the distal southeast bank viewed from west shore only.
Training and reserve photographs kept distinct; no additional Pudong-side exploration."""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-south-far-source-1885';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));R=D['R'];W,H,F=1400,700,1300.;views=[]
train=[44,50,55,59,67,73,79,83,88];reserve=[48,64,74,82,84]
for row in train+reserve:
 p=J/'original-panoramas-1497'/f"{cam[row]['id']}.jpg"
 if not p.exists():continue
 c=np.array(D['C'][row]);f=np.array([.82,.02,.57]);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);xx,yy=np.meshgrid(np.arange(W),np.arange(H));ray=f+(xx[...,None]-(W-1)/2)*r/F-(yy[...,None]-(H-1)/2)*u/F;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@R[row];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(p).convert('RGB'));hh,ww=im.shape[:2];x=th/(2*np.pi)*ww-.5;y=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(rgb).save(O/f'{row}-source-private.png')
 views.append({'row':row,'C':c.tolist(),'target':(c+30*f).tolist(),'W':W,'H':H,'F':F,'role':'training' if row in train else 'reserve'})
(O/'south-far-cameras-public.json').write_text(json.dumps({'limits':'Native source calibrated perspective views of distal south/east skyline as seen from west Bund. Training rows only used in fitting; reserve colors not used.','views':views},indent=2))
