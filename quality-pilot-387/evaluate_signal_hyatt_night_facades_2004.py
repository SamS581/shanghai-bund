"""Fixed source-camera regions and radial-aware actual render comparison.
The reserve view was not used for source facade texture reconstruction.
Small distant targets and actual source motion blur limit precision."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'night-reference-perspective-eye-calibrations-private.json'))
# Region marks are predeclared source-local data, not embedded in code or
# used to alter candidate geometry. Separate train and reserve marks file.
boxes=json.load(open(R/'hyatt-night-evaluation-regions-private.json'))
out=[]
def read(p):return np.array(Image.open(p).convert('RGB')).astype(float)/255
def warp(im,i):
 f,k=D[str(i)]['parameters'][-2:];yy,xx=np.meshgrid(np.arange(756)+.5,np.arange(1008)+.5,indexing='ij')
 d=np.stack([(xx-504)/f,(yy-378)/f],-1);u=d.copy()
 for _ in range(10):u=d/(1+k*np.sum(u*u,axis=-1,keepdims=True))
 x=u[...,0]*f+504-.5;y=u[...,1]*f+378-.5
 return np.stack([map_coordinates(im[:,:,c],[y,x],order=1,mode='nearest')for c in range(3)],-1)
def enc(a):return Image.fromarray(np.uint8(np.clip(a*255,0,255)))
sheet=Image.new('RGB',(960,420),'#252525');draw=ImageDraw.Draw(sheet)
for j,i in enumerate((6,10)):
 src=np.asarray(Image.open(R/f'northern-night-expanded-originals-private/night-original-{i:02}.jpg').convert('RGB').resize((1008,756),Image.Resampling.LANCZOS)).astype(float)/255
 a=warp(read(R/f'hyatt-night-reference-{i:02}-prior-actual-private.png'),i);b=warp(read(R/f'hyatt-night-reference-{i:02}-0.95-actual-private.png'),i)
 t=boxes[str(i)]
 for tower,box in t['towers'].items():
  x0,y0,x1,y1=map(int,box);sl=np.s_[y0:y1,x0:x1,:];e=np.abs(a[sl]-src[sl]).mean();f=np.abs(b[sl]-src[sl]).mean()
  out.append(dict(row=i,part='training'if i==6 else 'reserve',tower=tower,regionPixels=(x1-x0)*(y1-y0),before=float(e),after=float(f),reduction=float(1-f/max(e,1e-8)),medianSourceRGB=np.median(src[sl],axis=(0,1)).tolist(),medianPriorRGB=np.median(a[sl],axis=(0,1)).tolist(),medianCandidateRGB=np.median(b[sl],axis=(0,1)).tolist()))
 lo,top,hi,bot=t['contactCrop']
 for k,(label,im) in enumerate((('source',src),('prior',a),('new',b))):
  x=k*320;y=j*210
  draw.text((x+4,y+2),f'{i} {label}',fill='white')
  p=enc(im).crop((lo,top,hi,bot)).resize((320,190),Image.Resampling.BICUBIC);sheet.paste(p,(x,y+16))
sheet.save(R/'hyatt-night-reference-comparison-private.jpg',quality=95)
(R/'hyatt-night-reference-actual-metrics-private.json').write_text(json.dumps(out,indent=2))
for q in out:print(q,flush=True)
