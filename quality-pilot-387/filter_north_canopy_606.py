"""Reject visibly contaminated orange facade and sky patches in 596's measured
foliage radiance. Preserve only source greens/dark neutrals, feather each face
boundary to avoid rectangular seams. Not a new reconstruction; independently
check real translated views before selection."""
import numpy as np,json,cv2
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');a=p/'north-canopy-596';b=p/'north-canopy-606';b.mkdir(exist_ok=True)
rep=json.load(open(a/'bake-report-private.json'));im=np.array(Image.open(a/'canopy-native-radiance-atlas.png').convert('RGBA'));A=im[:,:,3].astype('f4')/255;RGB=im[:,:,:3].astype('f4')/255;r,g,bl=RGB.transpose(2,0,1);mx=RGB.max(2);lum=(r*.2126+g*.7152+bl*.0722)
# Green or neutral deep evergreen shadows, not amber facade windows.
greenness=np.clip((g-r+.008)/.035,0,1)*np.clip((g-bl+.012)/.045,0,1);darkness=np.clip((.29-lum)/.14,0,1);neutralShadow=np.clip((.105-lum)/.06,0,1)*np.clip((.04-(mx-RGB.min(2)))/.025,0,1)
quality=np.maximum(greenness*darkness,neutralShadow*.7)
# Feather a physical patch's interior edges: no abrupt square source-color border.
T=rep['tileSize'];pad=rep['padding'];step=T+2*pad;y,x=np.mgrid[:A.shape[0],:A.shape[1]];u=x%step-pad;v=y%step-pad;bb=np.minimum.reduce([u,T-1-u,v,T-1-v]);edge=np.clip((bb+.15)/2.0,0,1)
new=A*quality*edge;im[:,:,3]=np.uint8(np.rint(new*255))
Image.fromarray(im).save(b/'canopy-native-radiance-atlas.png');np.savez_compressed(b/'assignment-private.npz',**dict(np.load(a/'assignment-private.npz')))
rep.update(sourceNativeTexelsResampled=int((new>.05).sum()),originalAlphaPixels=int((A>.05).sum()),retainedAlphaPixels=int((new>.05).sum()),integratedAlphaReduction=1-float(new.sum()/A.sum()),limits='Strict source dark-green color and feathered per-face alpha, to reject observed color leakage. Inferred 3D core, not measured leaf surfaces. Actual validation pending.')
(b/'bake-report-private.json').write_text(json.dumps(rep,indent=2));print(rep)
