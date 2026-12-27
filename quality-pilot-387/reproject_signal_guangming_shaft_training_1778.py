"""Additional already-declared training positions for the Guangming shaft; local façade reserves unchanged."""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-guangming-shaft-1778';O.mkdir(exist_ok=True);base=json.load(open(J/'signal-south-guangming-1768/guangming-context-public.json'));v=base['views'][0];W,H,F=v['W'],v['H'],v['F'];target=np.asarray(v['target'])
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=D['C'],D['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));uu,vv=np.meshgrid((np.arange(W)-(W-1)/2)/F,-(np.arange(H)-(H-1)/2)/F)
extra=[]
for i in [71,74,75,83,84,86]:
 f=target-C[i];f/=np.linalg.norm(f);ri=np.cross(f,[0,1,0]);ri/=np.linalg.norm(ri);up=np.cross(ri,f);ray=f+uu[...,None]*ri+vv[...,None]*up;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@R[i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=th/(2*np.pi)*ww-.5;y=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(rgb).save(O/f'source{i}-guangming-private.jpg',quality=94)
 extra.append({'row':i,'C':C[i].tolist(),'target':target.tolist(),'W':W,'H':H,'F':F,'role':'train'});print(i,flush=True)
(O/'shaft-training-extra-public.json').write_text(json.dumps({'limits':'Six existing training positions (used for previous physical parapet fit). Preserve all three prior local building reserve rows 62/69/70 and prior local parapet reserve rows.','views':extra},indent=2))
