"""Normalize the endpoint source atlas broad baked lighting for use in
alternate day/night physical illumination, preserving masked observed grain."""
import json,numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');stem='original-corridor-endpoint-context-native-tile-0';rgb=np.asarray(Image.open(R/f'{stem}-atlas-private.jpg').convert('RGB'),np.float32)/255;mask=np.asarray(Image.open(R/f'{stem}-mask-private.png').convert('L'),np.float32)/255;base=np.array(json.load(open(R/'original-corridor-native-stone-intrinsic-prep-private.json'))['baseRGB'])
m=(mask>.05).astype(np.float32);S=gaussian_filter(m,22.,mode='nearest');low=gaussian_filter(rgb*m[...,None],(22.,22.,0.),mode='nearest')/np.maximum(S[...,None],.01);d=rgb-low;lum=d.mean(-1);chrom=d-lum[...,None];detail=.70*np.clip(lum,-.11,.055)[...,None]+.22*np.clip(chrom,-.045,.045);raw=np.clip(base+detail,0,1);valid=m>0;raw[~valid]=base;soft=np.clip(gaussian_filter(mask,3.),0,1)*m
Image.fromarray(np.uint8(raw*255)).save(R/f'{stem}-intrinsic-private.jpg',quality=96,subsampling=0);Image.fromarray(np.uint8(soft*255)).save(R/f'{stem}-intrinsic-mask-private.png')
print('masked source pixels',int(valid.sum()),'prior broad luminance spread',float(np.std(rgb[valid].mean(-1))),'normalized',float(np.std(raw[valid].mean(-1))),flush=True)
