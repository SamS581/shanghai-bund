"""Experimental illumination-normalized native stone color, using observed
masked texture detail rather than treating baked shadows and color casts as
albedo. Preserve source evidence and the existing physical slab/joint shader.
No claim of independently measured reflectance."""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
data=[];samples=[]
for reg in ('fourth','fifth','sixth'):
 D=json.load(open(R/f'original-corridor-{reg}-native-deck-tile-metrics-private.json'))
 for q in D['tiles']:
  i=q['index'];stem=f'original-corridor-{reg}-native-tile-{i}';rgb=np.asarray(Image.open(R/f'{stem}-atlas-private.jpg').convert('RGB'),np.float32)/255;mask=np.asarray(Image.open(R/f'{stem}-mask-private.png').convert('L'),np.float32)/255;good=mask>.85;samples.append(rgb[good][::100]);data.append((stem,rgb,mask))
base=np.median(np.concatenate(samples),axis=0);base=.60*base+.40*np.repeat(base.mean(),3);out=[]
for stem,rgb,mask in data:
 # Source patches of broad chromatic/shadow variation are not stable albedo.
 # Keep high-frequency observed grain and moderate persistent dark bands.
 m=(mask>.05).astype(np.float32);S=gaussian_filter(m,22.,mode='nearest');low=gaussian_filter(rgb*m[...,None],(22.,22.,0.),mode='nearest')/np.maximum(S[...,None],.01)
 d=rgb-low;lum=d.mean(-1);chrom=d-lum[...,None]
 keep=np.clip(lum,-.11,.055);detail=.70*keep[...,None]+.22*np.clip(chrom,-.045,.045)
 raw=np.clip(base+detail,0,1);valid=m>0;raw[~valid]=base
 # Feather *within* supported source, never paint unknown texels.
 soft=np.clip(gaussian_filter(mask,3.),0,1)*m
 Image.fromarray(np.uint8(raw*255)).save(R/f'{stem}-intrinsic-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(soft*255)).save(R/f'{stem}-intrinsic-mask-private.png')
 out.append(dict(tile=stem,supportedPixels=int(valid.sum()),rawRGBSpread=float(np.std(rgb[valid].mean(-1)))if valid.any()else 0.,normalizedRGBSpread=float(np.std(raw[valid].mean(-1)))if valid.any()else 0.))
report=dict(baseRGB=base.tolist(),tiles=out,limits='Source-based approximate intrinsic color normalization: broad illumination and occlusion artifacts attenuated, clipped grain/detail retained, prior physical geometry and slab shader untouched. Independent actual A/B required.')
(R/'original-corridor-native-stone-intrinsic-prep-private.json').write_text(json.dumps(report,indent=2));print('normalized',len(out),'tiles','base RGB',base.tolist(),flush=True)
