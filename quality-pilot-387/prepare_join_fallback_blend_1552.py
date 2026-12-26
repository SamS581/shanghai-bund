"""Do not claim filled texels measured. A continuous source-conditioned
low-frequency color fallback for holes in actual atlas. Nearest observed
support only within .8m, smooth confidence feather; distant missing areas
use estimated palette and physical high frequency material. Comparison
candidate, source support unchanged."""
from pathlib import Path
import numpy as np,cv2,json
from scipy.ndimage import distance_transform_edt,gaussian_filter
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-join-ground-blend-1552';D.mkdir(exist_ok=True);a=json.load(open(P/'west-join-ground-atlas-1541/join-ground-atlas-1541-public.json'));q=cv2.imread(str(P/'west-join-ground-atlas-1541/join-ground-dusk-atlas.png'),-1);M=q[...,3]>0;H,W=M.shape;pitch=a['pitchM'];dist,idx=distance_transform_edt(~M,return_indices=True);nearest=q[idx[0],idx[1],:3].astype('f4')/255.;observed=q[...,:3].astype('f4')/255.;med=np.median(observed[M],axis=0)
# Weighted Gaussian low-frequency ground tone. Treat source support
# explicitly; nearest fills not measurements. Smooth at .12m scale.
W0=M.astype('f4');src=np.zeros_like(observed)
for k in range(3):
 src[...,k]=gaussian_filter(observed[...,k]*W0,3)/np.maximum(gaussian_filter(W0,3),1.e-5)
local=dist*pitch;fade=np.exp(-(local/.50)**2);good=local<.8;fallback=nearest*fade[...,None]+med[None,None]*(1-fade[...,None]);fallback[~good]=med
# Preserve original observed detail exactly on support; use confidence
# only to soften near edges in shader. Color candidate full plane opaque
# in intended strip; provenance stored separately.
# Blend fallback nearest into smooth estimate around a measured boundary.
k=gaussian_filter(fallback,2,sigma=[2,2,0])if False else np.stack([gaussian_filter(fallback[...,i],1.6)for i in range(3)],-1)
full=np.where(M[...,None],observed,k);conf=np.where(M,1.,np.where(good,.35*fade,0.));out=(full*255).clip(0,255).astype('u1');cv2.imwrite(str(D/'join-ground-dusk-blend-candidate.png'),out);cv2.imwrite(str(D/'join-ground-provenance-1552.png'),np.where(M,255,np.where(good,100,0)).astype('u1'));cv2.imwrite(str(D/'join-ground-confidence-1552.png'),(conf*255).astype('u1'))
rep={'originalSupportM2':float(M.sum()*pitch*pitch),'inferredNearbyUnder0p8M2':float((~M&good).sum()*pitch*pitch),'farNeutralFallbackM2':float((~M&~good).sum()*pitch*pitch),'medianSourceBGR':med.tolist(),'originalTexelsBitExact':bool(np.array_equal(out[M],q[M,:3])),'limits':'Estimated fill is NOT reconstructed photographic area. This is a render test to remove jarring discontinuity, preserve source-observed pixels, and use procedurally shaded details for missing texture. No performance claim before actual comparison.'};(D/'join-ground-blend-1552-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
