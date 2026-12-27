"""Second local fixed-cart reserve source row60, not used in cart fit/bake."""
import json,numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-vendor-fixtures-1954';D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
i=60;W,H,F=840,600,432.;f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f);x,y=np.meshgrid(np.arange(W),np.arange(H));v=f+(x[...,None]-(W-1)/2)*r/F-(y[...,None]-(H-1)/2)*u/F;v/=np.linalg.norm(v,axis=-1)[...,None];loc=v@D['R'][i];theta=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));a=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=a.shape[:2];X=theta/(2*np.pi)*ww-.5;Y=(.5-el/np.pi)*hh-.5;im=np.stack([map_coordinates(a[:,:,k],(Y,X),order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(im).save(O/'source60-cart-reserve-private.png');q={'row':i,'C':D['C'][i].tolist(),'target':(D['C'][i]+25*f).tolist(),'W':W,'H':H,'F':F}
(O/'cart-reserve60-public.json').write_text(json.dumps(q,indent=2))
