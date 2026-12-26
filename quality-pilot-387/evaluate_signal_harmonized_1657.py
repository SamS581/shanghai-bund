"""Fixed source-training comparison, actual ray first-hit + static
semantic ground mask, no independent appearance claim."""
import numpy as np,cv2,json
from pathlib import Path
from PIL import Image
p=Path(__file__).resolve().parent;J=p/'journey-expansion-1493';A=J/'signal-compact-context-actual-1651';B=J/'signal-compact-rail-context-actual-1656';D=J/'signal-paving-harmonized-actual-1657';C0=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=C0['C'];R=C0['R'];out=[]
def unit(v):return v/np.linalg.norm(v)
for key,i,t,F in [('source65-context',65,[191,-5.5,546.8],850),('source62-context',62,[191.5,-4.1,518],720)]:
  m=np.load(D/f'{key}-actual-matmask-private.npy');h,w=m.shape;xx,yy=np.meshgrid(np.arange(w)*4+1.5,np.arange(h)*4+1.5);f=unit(np.array(t)-C[i]);r=unit(np.cross(f,[0,1,0]));u=np.cross(r,f);q=f+(xx[...,None]-539.5)/F*r+(359.5-yy[...,None])/F*u;q/=np.linalg.norm(q,axis=-1,keepdims=True);loc=q@R[i];P=J/'west-full-masks-1564';labels=cv2.imread(str(P/f'camera-{i:02d}-labels.png'),0);static=cv2.imread(str(P/f'camera-{i:02d}-static.png'),0);H,W=labels.shape
  X=(np.mod(np.arctan2(loc[...,0],-loc[...,2]),2*np.pi)*W/(2*np.pi)-.5).astype('f4');Y=((.5-np.arcsin(np.clip(loc[...,1],-1,1))/np.pi)*H-.5).astype('f4');ll=cv2.remap(labels,X,Y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);ss=cv2.remap(static,X,Y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
  mask=(m>=0)&np.isin(ll,[0,1])&(ss>0)
  def sample(path):
   v=np.array(Image.open(path).convert('RGB')).astype('f4')/255;return cv2.remap(v,xx.astype('f4'),yy.astype('f4'),cv2.INTER_LINEAR)
  ref=sample(A/f'source{i}-reference-private.jpg');before=sample(B/f'{key}.png');after=sample(D/f'{key}.png');rows=[]
  for k in (-1,0,1,2):
   z=mask if k<0 else mask&(m==k);n=int(z.sum())
   if n:rows.append({'material':k,'fixedSamples':n,'beforeMeanRGBError':float(np.mean(abs(before[z]-ref[z]))),'afterMeanRGBError':float(np.mean(abs(after[z]-ref[z])))})
  out.append({'cameraIndex':i,'rows':rows,'fixedMaskGroundSamples':int(mask.sum())})
(D/'harmonized-fixed-source-public.json').write_text(json.dumps({'views':out,'limits':'Source training photographs, not whole-photo holdouts. Actual first-hit sample and static semantic ground labels fixed before comparing; source pose/geometry error remains.'},indent=2));print(json.dumps(out,indent=2))
