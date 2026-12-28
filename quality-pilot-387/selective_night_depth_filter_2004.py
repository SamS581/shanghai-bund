"""Preserve distant emissive-window detail from the actual physical render
while using the previously validated physical-guide denoiser in the near field.
Inputs are two versions of the same render and its actual depth pass.
No photo or generated imagery composited; scene itself unchanged."""
from pathlib import Path
from PIL import Image
import numpy as np
import sys
R=Path(sys.argv[1]);tag=sys.argv[2]
a=np.array(Image.open(R/f'right-lantern-local-night-{tag}-private.png').convert('RGB')).astype(np.float32)
b=np.array(Image.open(R/f'night-guide-denoised-{tag}-proof-private.png').convert('RGB')).astype(np.float32)
d=np.load(R/f'northern-night-guide-{tag}-private.npz')['depth'][...,0]
assert a.shape==b.shape and a.shape[:2]==d.shape
# Distant emissive facades contain valid high frequencies; preserve 86% of
# the unfiltered display output beyond 400 m. Sky is separately filtered.
x=np.clip((d-180)/220,0,1);x=x*x*(3-2*x);weight=1-.86*x;weight=np.where(d>1e7,1.,weight)
z=np.uint8(np.clip(np.round(a*(1-weight[...,None])+b*weight[...,None]),0,255))
Image.fromarray(z).save(R/f'night-guide-selective-{tag}-proof-private.png')
