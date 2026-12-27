"""Inferred continuation only: source-observed column median color extends
the actual light/dark paving bands, with approximate slab joints. Native
observations remain separate in the alpha-gated original texture."""
from pathlib import Path
import numpy as np
from PIL import Image
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');a=np.array(Image.open(O/'stairwell-local-platform-atlas-private.png').convert('RGBA'));H,W=a.shape[:2];m=a[:,:,3]>220
cols=np.nanmedian(np.where(m[...,None],a[:,:,:3].astype(float),np.nan),axis=0);idx=np.flatnonzero(np.isfinite(cols[:,0]));assert len(idx)>W/2
for channel in range(3):cols[:,channel]=np.interp(np.arange(W),idx,cols[idx,channel])
rng=np.random.default_rng(174);t=np.tile(cols[None],(H,1,1));t+=rng.normal(0,2.3,(H,W,1));u=np.arange(W)/190;v=np.arange(H)/190;gx=np.minimum(u%1.2,1.2-u%1.2)<.008;gy=np.minimum(v%.60,.60-v%.60)<.008;t-=(gy[:,None]|gx[None,:])[...,None]*9
Image.fromarray(np.uint8(np.clip(t,0,255))).save(O/'stairwell-local-platform-inferred-fallback-private.png')
