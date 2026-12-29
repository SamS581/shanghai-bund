"""Measure diffuse image-space water color/texture characteristics in
training-only source polygons. They do not determine wave height or optical
material uniquely; the physical shader is a bounded visual hypothesis."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
C={q['row']:q for q in json.load(open(R/'original-corridor-next-water-training-cameras-private.json'))}
A=json.load(open(R/'original-corridor-water-training-rois-private.json'));out=[];allpix=[]
for i,b in A.items():
 q=C[int(i)];assert q['part']=='train';im=np.asarray(Image.open(R/f'original-corridor-{i}-train-source-private.jpg').convert('RGB'),float)/255
 x,y,X,Y=b;a=im[y:Y,x:X];flat=a.reshape(-1,3)
 # Exclude brightness outliers, highlights and distant boats; derive rough
 # ripple image statistics on low-saturation, midtone pixels only.
 med=np.median(flat,axis=0);m=np.mean(abs(a-med),-1)<.1;allpix.append(a[m])
 gray=a.mean(-1);hp=gray-gaussian_filter(gray,2.5)
 gx=np.diff(gray,axis=1);gy=np.diff(gray,axis=0)
 out.append(dict(row=int(i),count=int(m.sum()),median=np.median(a[m],0).tolist(),highpassStd=float(hp[m].std()),horizontalDerivativeRms=float(np.sqrt(np.mean(gx[m[:,1:]&m[:,:-1]]**2))),verticalDerivativeRms=float(np.sqrt(np.mean(gy[m[1:]&m[:-1]]**2)))))
pix=np.concatenate(allpix);rgb=np.median(pix,0);rec=dict(trainingViews=len(out),samples=len(pix),medianRGB=rgb.tolist(),medianHighpassStd=float(np.median([q['highpassStd'] for q in out])),views=out,limits='Source photo color and image texture diagnostics, not physical wave height, true reflectance or hydrodynamic reconstruction.')
(R/'original-corridor-water-appearance-fit-private.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)
