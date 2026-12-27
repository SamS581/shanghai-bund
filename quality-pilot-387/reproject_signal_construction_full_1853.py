"""Native source construction building views centered on full scaffold and roof; prior calibrated cameras fixed."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-adjacent-construction-source-1853';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));cams={q['row']:q for q in json.load(open(J/'signal-south-guangming-1768/guangming-context-public.json'))['views']};R=D['R'];views=[]
W,H,F=1100,850,900.;target=np.array([166.,18.,585.])
# use previous pose-height adjustment for known views; never fit reserve colors.
for row in [59,63,67,73,77,81,62,69,70]:
 q=cams[row];c=np.array(q['C']);f=target-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);xx,yy=np.meshgrid(np.arange(W),np.arange(H));ray=f+(xx[...,None]-(W-1)/2)*r/F-(yy[...,None]-(H-1)/2)*u/F;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@R[row];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[row]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=th/(2*np.pi)*ww-.5;y=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(rgb).save(O/f'{row}-source-private.png')
 views.append({'row':row,'C':c.tolist(),'target':target.tolist(),'W':W,'H':H,'F':F,'role':q['role']})
(O/'construction-cameras-public.json').write_text(json.dumps({'views':views,'limits':'Existing pose calibration unchanged. Train only on 59/63/67/73/77/81. Local reserves 62/69/70.'},indent=2))
