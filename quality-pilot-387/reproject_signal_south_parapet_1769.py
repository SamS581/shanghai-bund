"""Reproject authorized native panorama training crops to a single geo-referenced southern roadside target."""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import map_coordinates
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-south-parapet-views-1769';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=D['C'],D['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
W,H,F=1100,850,640.;target=np.array([210.,5.,601.]);uu,vv=np.meshgrid((np.arange(W)-(W-1)/2)/F,-(np.arange(H)-(H-1)/2)/F)
train=[71,72,73,74,75,76,77];reserve=[78,79,80]
d={'views':[],'train':train,'reserves':reserve,'pathCentersXZ':C[55:95][:,[0,2]].tolist()}
for i in train+reserve:
 f=target-C[i];f/=np.linalg.norm(f);ri=np.cross(f,[0,1,0]);ri/=np.linalg.norm(ri);up=np.cross(ri,f);ray=f+uu[...,None]*ri+vv[...,None]*up;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@R[i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=th/(2*np.pi)*ww-.5;y=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(rgb).save(O/f'source{i}-parapet-private.jpg',quality=94)
 d['views'].append({'row':i,'C':C[i].tolist(),'target':target.tolist(),'W':W,'H':H,'F':F,'role':'train'if i in train else'local reserve'})
(O/'parapet-camera-public.json').write_text(json.dumps(d,indent=2));print('source rows',len(d['views']))
