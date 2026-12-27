"""Extract relative grain and slab color from selected local dusk atlas,
as explicitly inferred lighting-neutral PBR albedo for day/night. This is
not a measurement of true daylight or nighttime colors."""
import numpy as np,cv2,json
from pathlib import Path
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
a=cv2.imread(str(O/'stairwell-local-platform-atlas-private.png'),-1);b=cv2.imread(str(O/'stairwell-local-platform-inferred-fallback-private.png'),-1)[:,:,:3]
alpha=np.float32(a[:,:,3])/255;rgb=(a[:,:,:3]*alpha[...,None]+b*(1-alpha[...,None]))/255
lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);lum=np.sum(lin*[.0722,.7152,.2126],axis=2);obs=alpha>.85;med=float(np.median(lum[obs]));base=np.clip(.38*(lum/max(med,.05))**.80,.12,.60)
# neutral warm granite, matching surrounding physically shaded paving; retain
# local color contrast and grain rather than copying captured dusk lighting.
chroma=lin/np.maximum(lum[...,None],.02);chroma=np.clip(chroma,.8,1.2);albedo=base[...,None]*(.8+.2*chroma)*[.94,.98,1.025];albedo=np.clip(albedo,.02,.76)
s=np.where(albedo<=.0031308,12.92*albedo,1.055*albedo**(1/2.4)-.055)
cv2.imwrite(str(O/'stairwell-shared-mode-inferred-albedo-private.png'),np.uint8(np.clip(s*255,0,255)))
# Fine surface relief only, not shadows or broad color bands.
smooth=cv2.GaussianBlur(lum.astype(np.float32),(0,0),3.5);high=np.clip((lum-smooth)*2.0,-.09,.09);height=np.uint8(np.clip((.5+high)*255,0,255));cv2.imwrite(str(O/'stairwell-shared-mode-inferred-relief-private.png'),height)
report={'limits':'Relative actual dusk stone color and local atlas coverage, neutralized and normalized to prior physical stone base reflectance. Inferred albedo and fine grain, not independently measured true day/night material. Supports shared actual geometry with actual scene lighting.','observedPixelCount':int(obs.sum()),'sourceLuminanceMedian':med,'targetLinearReflectance':.38,'p05p95LinearReflectance':np.quantile(base,[.05,.95]).tolist(),'size':[a.shape[1],a.shape[0]]}
(O/'stairwell-shared-mode-inferred-albedo-public.json').write_text(json.dumps(report,indent=2));print(report)
