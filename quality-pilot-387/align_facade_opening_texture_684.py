"""Align native dusk radiance strip boundaries to physically measured opening
axes on the shared building body. Uses actual source color and measured
opening widths, not holdout fitting. No interpolation of missing view data."""
import numpy as np,json,cv2
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
p=Path('quality-pilot-387');d=p/'customs-front-661';s=p/'customs-side-672';re=json.load(open(d/'window-axes-662-private.json'));rw=json.load(open(d/'window-strip-widths-669-private.json'));rn=json.load(open(s/'north-side-axes-673-private.json'));e=json.load(open(d/'main-facade-663-report-private.json'));n=json.load(open(s/'north-facade-674-report-private.json'))
ce=re['alongCenterM']+np.array([-2*re['internalBaySpacingM']-re['outerBaySpacingM'],-2*re['internalBaySpacingM'],-re['internalBaySpacingM'],0,re['internalBaySpacingM'],2*re['internalBaySpacingM'],2*re['internalBaySpacingM']+re['outerBaySpacingM']]);cn=np.sort(rn['windowEOffsetsM']);reports={}
for name,src,ar,centers,halves in [('east',d/'main-facade-663-rgba.png',e['alongRangeM'],ce,np.array(rw['perStripWidthsM'])*.45),('north',s/'north-facade-674-rgba.png',n['eastRangeM'],cn,np.full(5,.78))]:
 A=np.asarray(Image.open(src).convert('RGBA'),dtype='f4')/255.;H,W=A.shape[:2];a,b=ar;X=a+(np.arange(W)+.5)/W*(b-a);lum=A[...,:3].mean(-1);dark=gaussian_filter1d(((lum<.29)&(A[...,3]>.5))[int(H*.13):int(H*.86)].mean(0),3)
 t=[a];u=[a];rows=[]
 for c,h in zip(centers,halves):
  ids=np.where(abs(X-c)<min(1.7,h+.7))[0]
  if not len(ids) or dark[ids].max()<.2:continue
  j=ids[np.argmax(dark[ids])];peak=dark[j];k=j
  while k>0 and dark[k-1]>.48*peak and X[k-1]>c-1.7:k-=1
  l=j
  while l<W-1 and dark[l+1]>.48*peak and X[l+1]<c+1.7:l+=1
  if l-k<3:continue
  sc=float(np.average(X[k:l+1],weights=dark[k:l+1]+.001));L=float(X[k]);R=float(X[l]);t.extend([float(c-h),float(c),float(c+h)]);u.extend([L,sc,R]);rows.append(dict(measuredCenter=float(c),sourceDarkCenter=sc,sourceDarkWidthM=R-L,targetOpeningWidthM=float(2*h)))
 t.append(b);u.append(b)
 # If a pair of neighboring windows overlaps, preserve monotonic mapping.
 z=np.maximum.accumulate(np.array(u));U=np.interp(X,t,z);U=(U-a)/(b-a)*W-.5;V=np.arange(H,dtype='f4');U,V=np.meshgrid(U.astype('f4'),V);out=cv2.remap(A,U,V,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE);Image.fromarray((np.clip(out,0,1)*255).astype('u1'),'RGBA').save(s/f'{name}-aligned-dusk-684-rgba.png')
 reports[name]={'rows':rows,'limits':'Source dark-boundary adaptation to measured aperture geometry, no independent render used to tune texture.'}
(s/'aligned-facades-684-report-private.json').write_text(json.dumps(reports,indent=2));print(reports)
