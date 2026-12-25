"""Compare actual registered reference views and new independent walking
views; only predefined source lower pavement in measured local bounds,
exclude baseline model crowd and use baseline upward-normal mask.
No selection from source-reference colors; stripe geometry fit from native
training source only. No photometric claim for eye-height nonmatched views.
"""
import numpy as np,json,cv2,os
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'local-stripes-1152-actual';M=json.load(open('release382/Full-scene/scene-manifest.json'));poses=json.load(open(p/'day-pose-1138/poses-1138-private.json'));manifest=json.load(open('private-day-holdout/manifest.json'))['views'];ref=p/'north-day-holdout-473';cases=['held-0','held-3','south-offset-day','south-offset-dusk']
def gy(x,z):
 a,b,c=M['pavement']['planeYXZ'];g=a*x+b*z+c
 for q in M['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);g=g*(1-t)+(a*x+b*z+c)*t
 return g
proof=Image.new('RGB',(640*3,4*510),'#222');dr=ImageDraw.Draw(proof);rows=[]
for i,key in enumerate(cases):
 a=Image.open(d/'base'/f'{key}-oidn.png').convert('RGB');b=Image.open(d/'stripes'/f'{key}-oidn.png').convert('RGB');A=np.asarray(a,'f4')/255;B=np.asarray(b,'f4')/255;H,W=A.shape[:2]
 if not key.startswith('held-'):
  rows.append({'case':key,'noMatchedReference':True,'meanFrameRGBChange':float(abs(A-B).mean())});r=None
 else:
  k=int(key[-1]);q=poses[str(k)];C=np.array(q['cameraWorldM']);w,x,y,z=q['quatWXYZ'];R=Rotation.from_quat([x,y,z,w]).as_matrix();q=manifest[k];K=np.array(q['K']);K[0]*=W/q['size'][0];K[1]*=H/q['size'][1];yy,xx=np.mgrid[:H,:W];ray=np.stack([(xx+.5-K[0,2])/K[0,0],(yy+.5-K[1,2])/K[1,1],np.ones_like(xx)],-1)@R;den=ray[...,1];t=np.clip((gy(C[0],C[2])-C[1])/np.minimum(den,-1e-5),0,40)
  for j in range(8):
   x=C[0]+ray[...,0]*t;z=C[2]+ray[...,2]*t;t=np.clip((gy(x,z)-C[1])/np.minimum(den,-1e-5),0,40)
  x=C[0]+ray[...,0]*t;z=C[2]+ray[...,2]*t;normal=cv2.imread(str(d/'base'/key/'normal-0001.exr'),cv2.IMREAD_UNCHANGED);assert normal.shape==(H,W)
  mask=(yy>H*.70)&(den<-.02)&(t>1)&(t<25)&(normal>.96)&(x>8.5)&(x<25)&(z>104.1)&(z<122)
  if k==3:mask&=~((xx>W*.39)&(xx<W*.61))
  r=Image.open(ref/f'day-held-{k:02d}-ref.png').convert('RGB').resize((W,H),Image.Resampling.LANCZOS);F=np.asarray(r,'f4')/255;e0=abs(A-F).mean(-1);e1=abs(B-F).mean(-1);n=int(mask.sum());rows.append({'case':key,'fixedGroundPixels':n,'baselineActualMAE':float(e0[mask].mean()) if n else None,'candidateActualMAE':float(e1[mask].mean()) if n else None,'fixedGroundReduction':float(1-e1[mask].mean()/e0[mask].mean()) if n else None})
 for j,(im,label) in enumerate([(r,'Registered source' if r is not None else 'No matched source'),(a,'Existing physical stripe'),(b,'Measured local band candidate')]):
  if im:proof.paste(im.resize((640,480)),(j*640,i*510))
  dr.text((j*640+3,i*510+485),f'{key} | {label}',fill='white')
proof.save(d/'stripe-1152-comparison-private.jpg',quality=94);(d/'stripe-1152-evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual physical renders at same preregistered reference cameras and eye-height day/dusk. Fixed lower pavement mask, baseline up-normal, measured local spatial bounds. No reference colors in fit. No matched source for translated eye views.'},indent=2));print(rows)
