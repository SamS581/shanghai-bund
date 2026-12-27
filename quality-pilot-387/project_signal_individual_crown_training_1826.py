"""Source-only training image projections for individual crown annotation.
Retain camera pose and root/volume bounds from the selected calibrated capture.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-tree-fine-evidence-1814';O=J/'signal-tree-instance-training-1826';O.mkdir(exist_ok=True);D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');R,C=D['R'],D['C'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
roots={n:np.load(A/f'tree-{n}-fine-private.npz')['root']for n in ['A','B']};P={n:np.load(A/f'tree-{n}-fine-private.npz')['P'][np.load(A/f'tree-{n}-fine-private.npz')['keep']]for n in roots}
W,H,F=800,650,510.
rows=[73,75,76,77,81,83,84,86];rep=[];mont=Image.new('RGB',(1600,4*420),'#222222');draw=ImageDraw.Draw(mont)
for j,i in enumerate(rows):
 c=C[i];target=np.array([216.5,3.1,583.6]);f=target-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
 xx,yy=np.meshgrid(np.arange(W),np.arange(H));ray=f+(xx[...,None]-(W-1)/2)*r/F-(yy[...,None]-(H-1)/2)*u/F;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@R[i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=th/(2*np.pi)*ww-.5;y=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1);img=Image.fromarray(rgb);img.save(O/f'{i}-source-private.jpg',quality=93)
 def proj(a):
  v=np.array(a)-c;z=v@f;return np.stack([(W-1)/2+F*(v@r)/z,(H-1)/2-F*(v@u)/z],-1)
 dr=ImageDraw.Draw(img);points={}
 for n,col in [('A','#ff733b'),('B','#46eaff')]:
  p=proj(roots[n]);q=proj(P[n]);mn=q.min(0);mx=q.max(0);dr.rectangle((*mn,*mx),outline=col,width=2);dr.ellipse((p[0]-5,p[1]-5,p[0]+5,p[1]+5),outline=col,width=3);dr.text((p[0]+6,p[1]-8),n,fill=col);points[n]={'forkPx':p.tolist(),'boundPx':[mn.tolist(),mx.tolist()]}
 img.save(O/f'{i}-annotated-private.jpg',quality=90)
 # montage scaling 0.61, labels
 q=img.resize((512,416));x0=(j%2)*800;y0=j//2*420;mont.paste(q,(x0+144,y0+3));draw.text((x0+10,y0+8),str(i),fill='white')
 rep.append({'row':i,'C':c.tolist(),'target':target.tolist(),'W':W,'H':H,'F':F,'projectedPriorBounds':points})
(O/'crown-training-cameras-public.json').write_text(json.dumps({'views':rep,'limits':'Training cameras only, exact prior C/R; root and volumetric envelope inferred. No reserve color.'},indent=2));mont.save(O/'training-crown-review-private.jpg',quality=92)
