"""Fresh local northern skyline reserve camera row57, excluded from manual night landmark and
hotel tests; original calibrated panorama perspective. Prior earlier global assets may have seen
this capture, so this is a local integration reserve, not a wholly unseen project photo.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-reintegrated-context-1941';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));i=57;W,H,F=840,600,432.;C=D['C'][i];f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f);x,y=np.meshgrid(np.arange(W),np.arange(H));ray=f+(x[...,None]-(W-1)/2)*r/F-(y[...,None]-(H-1)/2)*u/F;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@D['R'][i];theta=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));a=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB'));hh,ww=a.shape[:2];X=theta/(2*np.pi)*ww-.5;Y=(.5-el/np.pi)*hh-.5;out=np.stack([map_coordinates(a[:,:,k],(Y,X),order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(out).save(O/'north-context-reserve57-private.png')
(O/'north-context-reserve57-public.json').write_text(json.dumps({'row':i,'C':C.tolist(),'target':(C+25*f).tolist(),'W':W,'H':H,'F':F,'role':'local new integration reserve; prior project use unknown'},indent=2))
