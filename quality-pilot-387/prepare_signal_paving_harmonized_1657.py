"""Material-specific robust photographic low frequency and inferred
appearance fill. Source support is preserved separately and not
represented by these full-coverage appearance maps."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
p=Path(__file__).resolve().parent;J=p/'journey-expansion-1493';D=J/'signal-plaza-paving-bands-candidate';S=J/'signal-paving-preserved-atlas-1646';O=J/'signal-paving-harmonized-1657';O.mkdir(exist_ok=True)
a=np.load(D/'continuous-plaza-geometry-v1-private.npz');rgba=np.array(Image.open(S/'plaza-observed-reused-old-private.png').convert('RGBA'));H,W=rgba.shape[:2];rgb=rgba[...,:3].astype('f4')/255;alpha=rgba[...,3]>127;matmask=np.full((H,W),-1,'i2')
for mid in range(3):
 mask=np.zeros((H,W),'u1')
 for u in a['UV'][a['M']==mid]:
  poly=np.rint(np.stack([u[:,0]*(W-1),(1-u[:,1])*(H-1)],1)).astype('i4');cv2.fillConvexPoly(mask,poly,1)
 matmask[mask>0]=mid
rep=[]
for mid in range(3):
 scope=matmask==mid;valid=scope&alpha;v=rgb[valid]
 if len(v)>100:
  med=np.median(v,0);mad=np.median(np.abs(v-med),0);lo=med-np.maximum(2.6*mad,.065);hi=med+np.maximum(2.6*mad,.065)
  # Keep subtle observed stains, remove extreme high/low color bleed
  # from hard projected mask borders. No new evidence in fill.
  bounded=np.clip(rgb,lo,hi);validf=valid.astype('f4');weight=gaussian_filter(validf,4.5,mode='nearest');num=np.stack([gaussian_filter(bounded[...,i]*validf,4.5,mode='nearest')for i in range(3)],-1);smooth=num/np.maximum(weight[...,None],1e-6)
  w=np.clip(weight/.45,0,1)*.74;im=med[None,None,:]*(1-w[...,None])+smooth*w[...,None]
 else:
  med=np.array([.365,.39,.41])if mid<2 else np.array([.579,.592,.625]);im=np.broadcast_to(med,(H,W,3)).copy();lo=med;hi=med
 # Outside actual class: neutral stable class color, not evidence.
 im[~scope]=med;Image.fromarray(np.uint8(np.clip(im,0,1)*255)).save(O/f'material-{mid}-lowfrequency-private.png')
 rep.append({'material':mid,'sourceSupportedTexels':int(valid.sum()),'classTexels':int(scope.sum()),'medianObservedSRGB':med.tolist(),'boundedColorLow':lo.tolist(),'boundedColorHigh':hi.tolist(),'inferredFullAppearanceOnly':True})
(O/'harmonized-paving-public.json').write_text(json.dumps({'materialStats':rep,'limits':'Photographic broad color on source supported texels, robust bounded 4.5-texel smoothing and per-material median fill across gaps. Generated full appearance is not measured or independently validated; stone joints are existing original physical texture.'},indent=2));print(rep)
