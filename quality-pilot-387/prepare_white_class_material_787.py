"""Separate native photo material classes. Prevent blurry photo window edges
from drawing on modeled stone. Use observed daylight glass core and stone
tone with narrow, explicitly inferred fill near class boundaries. Night
preserves actual color variations and interior lights on glass, bright stone
is extrapolated onto mismatched edge texels rather than copying the window.
No user or withheld image read."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt,gaussian_filter
p=Path('quality-pilot-387');d=p/'daylight-west-781';n=p/'night-west-783';day=np.asarray(Image.open(d/'actual-white-day-781-rgba.png').convert('RGBA'),dtype='f4')/255.;night=np.asarray(Image.open(n/'actual-white-night-783-rgba.png').convert('RGBA'),dtype='f4')/255.;dayY=day[...,:3]@np.array([.2126,.7152,.0722]);nightY=night[...,:3]@np.array([.2126,.7152,.0722])
def erode(m,r):return cv2.erode(m.astype('u1'),np.ones((r,r),'u1'))>0
def fill(R,M):
 I=distance_transform_edt(~M,return_distances=False,return_indices=True);return R[I[0],I[1]]
D=(day[...,3]>.65);N=(night[...,3]>.65);ds=erode(D&(dayY>.36),5);dg=erode(D&(dayY<.27),5)
ngmask=cv2.resize(dg.astype('u1'),(night.shape[1],night.shape[0]),interpolation=cv2.INTER_NEAREST)>0
ns=erode(N&(nightY>.60)&(~ngmask),5);ng=N&ngmask
r={}
for mode,A,classes,out in [('day',day,{'stone':ds,'glass':dg},d),('night',night,{'stone':ns,'glass':ng},n)]:
 for material,M in classes.items():
  # Measured color core. Extend only within source-supported photo mask;
  # keep physical geometry edge, no foreign material or photo silhouette.
  rgb=fill(A[...,:3],M);rgb=gaussian_filter(rgb,sigma=(.65,.65,0));alpha=A[...,3].copy()
  if mode=='day' and material=='stone':
   # Preserve physical 777 high-resolution detail. Mild source tone only.
   alpha*=.65
  if material=='glass':
   # Limit inferred extension to a narrow neighborhood of observed windows;
   # use the actual model material where the photo does not support glass.
   dist=distance_transform_edt(~M);alpha*=np.clip(1-(dist-2)/12,0,1)
  rgb=np.clip(rgb,0,1);Image.fromarray(np.uint8(np.dstack([rgb,alpha])*255+.5)).save(out/f'{mode}-{material}-787-rgba.png')
  r[f'{mode}-{material}']={'measuredClassPixels':int(M.sum()),'nonzeroAlphaPixels':int((alpha>.01).sum()),'medianMeasuredRGB':np.median(A[...,:3][M],axis=0).tolist()}
r['limits']='Separate photo stone and glazing only, source class masks inferred from brightness and day window appearance. Nearest same-material edge fill explicitly inferred, avoids projecting window onto stone; 2012 day and 2024 night CC BY-SA4.0, exposure and geometry imperfect.';(d/'white-class-787-public.json').write_text(json.dumps(r,indent=2));print(r)
