"""Fit bounded diffuse water reflectance response from three actual training
camera renders (1x/2x material only), using static water regions manually
chosen on training references. Fit in display-linear RGB, not heldout data."""
import numpy as np,json
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');q=p/'water-albedo-499-train';d=p/'rail-route-sources-491';Y,X=np.mgrid[0:384,0:384];data=[]
# Water-only rectangle below horizon, clear of lamp poles and moving boats.
boxes={'-149.87-train':(116,140,335,182,209),'79.58-train':(50,140,340,187,238),'249.61-train':(55,136,324,192,318)}
def lin(s):
 a=np.asarray(s,dtype='f4')/255.;return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
for key,(x0,y0,x1,y1,pole) in boxes.items():
 A=lin(Image.open(d/(key+'.jpg')).convert('RGB'));B=lin(Image.open(q/(key+'-base.png')).convert('RGB'));C=lin(Image.open(q/(key+'-double.png')).convert('RGB'));M=(X>=x0)&(X<=x1)&(Y>=y0)&(Y<=y1)&(abs(X-pole)>14)
 medA=np.median(A[M],0);medB=np.median(B[M],0);medC=np.median(C[M],0);slope=medC-medB
 gain=np.clip(1+(medA-medB)/np.maximum(slope,.025),.7,3.2);rgb=np.clip(np.array([.045,.064,.052])*gain,.032,.20)
 data.append({'case':key,'z':float(key.split('-train')[0]),'medTargetLinearRGB':medA.tolist(),'medBaseLinearRGB':medB.tolist(),'medDoubleLinearRGB':medC.tolist(),'fittedBaseColor':rgb.tolist(),'gain':gain.tolist(),'maskPixels':int(M.sum())})
r={'trainingFits':data,'limits':'Three source camera calibration; illumination, turbidity, exposure vary. Physically bounded diffuse albedo approximation; entire geometry and water reflection normals unchanged. Validate on withheld views before selection.'}
(q/'fit-report.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
