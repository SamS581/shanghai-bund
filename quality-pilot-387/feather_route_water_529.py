"""Prepare smooth supported source water visibility without changing RGB.
Run as sources become available; output is regenerable from local source data."""
import cv2,numpy as np
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
p=Path('quality-pilot-387/skyline-route-525')
for f in sorted(p.glob('*-water.webp')):
 dest=f.with_name(f.stem+'-feather.webp')
 if dest.exists():continue
 try:
  A=np.array(Image.open(f).convert('RGBA'))
 except OSError:continue
 valid=A[...,3]>160;dist=cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,5);A[...,3]=np.uint8(np.clip(dist/40,0,1)**.85*255+.5);Image.fromarray(A).save(dest,'WEBP',quality=97,method=3,exact=True)
