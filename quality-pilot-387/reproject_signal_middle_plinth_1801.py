"""New targeted crops from existing training cameras for intermediate parapet lamp plinth.
No local reserve pixels are sampled for optimization.
"""
import json,numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-middle-plinth-1801';O.mkdir(exist_ok=True);D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=D['C'],D['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));target=np.array([235.,0.8,589.]);W,H,F=1100,850,640.;uu,vv=np.meshgrid((np.arange(W)-(W-1)/2)/F,-(np.arange(H)-(H-1)/2)/F)
out={'limits':'Targeted visual crop toward midpoint between existing two triangulated plinth anchors; new source views limited to already declared training stations. 78–80 remain independent.','views':[]}
for i in [74,75,76,77,81,83,84]:
 f=target-C[i];f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);ray=f+uu[...,None]*r+vv[...,None]*u;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@R[i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=th/(2*np.pi)*ww-.5;y=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(rgb).save(O/f'source{i}-middle-private.jpg',quality=94);out['views'].append({'row':i,'C':C[i].tolist(),'target':target.tolist(),'W':W,'H':H,'F':F,'role':'train'});print(i,flush=True)
(O/'middle-plinth-camera-public.json').write_text(json.dumps(out,indent=2))
