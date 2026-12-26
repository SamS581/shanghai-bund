"""Derive bounded broad stone color from observed source texels. Fill unsupported
cells with nearby robust color aggregates, labeled inference, not observed
photo reconstruction. Preserve separate original source mask and geometry.
"""
from pathlib import Path
from PIL import Image
import numpy as np,json
from scipy.ndimage import distance_transform_edt,gaussian_filter
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';D=J/'west-full-ground-hires-1573';O=J/'signal-ground-fallback-actual-1668';O.mkdir(exist_ok=True)
a=np.array(Image.open(D/'full-west-dusk-atlas-private.png').convert('RGBA'));h,w=a.shape[:2]
# 10x10 original texels = 25 cm. Reject dark and saturated pixels from
# color aggregation, not from source provenance or original atlas.
H=int(np.ceil(h/10));W=int(np.ceil(w/10));med=np.full((H,W,3),np.nan,np.float32);counts=np.zeros((H,W),np.int32)
for y in range(H):
 for x in range(W):
  b=a[y*10:(y+1)*10,x*10:(x+1)*10];c=b[:,:,:3];gray=c.mean(2)
  ok=(b[:,:,3]>250)&(gray>65)&(gray<220)&((c.max(2)-c.min(2))<40)
  counts[y,x]=ok.sum()
  if ok.sum()>=12:med[y,x]=np.median(c[ok],axis=0)
good=counts>=12;dist,indices=distance_transform_edt(~good,return_indices=True);fill=med[indices[0],indices[1]];global_med=np.nanmedian(med.reshape(-1,3),axis=0)
# beyond 1.5 m do not claim photographic reconstruction; neutral source class fallback
atten=np.clip((dist-2)/4,0,1)[...,None];fill=fill*(1-atten)+global_med*atten
fill=gaussian_filter(fill,sigma=(1.1,1.1,0));Image.fromarray(np.uint8(np.clip(fill,0,255)+.5)).save(O/'broad-stone-color-inferred-private.png')
# Licensed CC0 real granite microtexture. Central tile patch removes unrelated
# supplier joints; the actual scene continues using its existing course spacing.
src=J/'external-day-assets-1629'/'granite_tile_04_Diffuse_2k.jpg';grain=np.asarray(Image.open(src).convert('L').crop((280,510,536,766)),np.float32)
# Retain the micrograin signal only, centered around 0.72 luminance.
g=grain-gaussian_filter(grain,4);g=np.clip(183+g*1.65,110,247).astype('uint8')
Image.fromarray(g).save(O/'licensed-granite-micrograin.png')
rep={'cellSizeM':.25,'cellCount':int(good.size),'observedRobustColorCells':int(good.sum()),'fallbackCells':int((~good).sum()),'nearbyWithin1_5m':int(((~good)&(dist<=6)).sum()),'longDistanceNeutralFallback':int((dist>6).sum()),'sourceMedianRGB':global_med.tolist(),'sourceMaterial':'Poly Haven granite_tile_04, CC0; interior tile crop, unrelated joints excluded','limits':'Color inferred from observed class median in unsupported cells. This is not recovered photo texture there; original atlas and mesh unchanged.'};(O/'ground-fallback-public.json').write_text(json.dumps(rep,indent=2))
