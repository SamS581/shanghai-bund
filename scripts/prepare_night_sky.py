"""Create a small location-captured HDR lighting map and sky-only tonal background.
Original: Poly Haven Shanghai Bund 1K HDR, CC0; see docs/ASSETS.md.
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
# Reuse the Radiance loader/writer without invoking its daylight conversion.
source=Path('scripts/prepare_sky.py').read_text().split('rgb=decode(sys.argv[1])')[0]
exec(source)
rgb=decode(sys.argv[1]);factor=.018/max(float(np.median(rgb[:256])),1e-6)
rgb=np.clip(rgb*factor,0,12)
encode(rgb.reshape(128,4,256,4,3).mean(axis=(1,3)),'public/sky/shanghai-night.hdr')
# Row-wise median of the photographed upper sky, blended to an approximate
# atmospheric horizon. The display sky deliberately excludes the city/river.
sky=np.median(rgb[:150],axis=1);top=sky[:40].mean(axis=0);horizon=sky[-30:].mean(axis=0)
out=np.zeros((256,512,3),np.float32)
for y in range(256):
 t=min(1,y/128);v=top*(1-t)+horizon*t
 out[y,:,:]=v*(1.05 if y<128 else .85)
ldr=np.clip(out/(out+.55),0,1)**(1/2.2)
Image.fromarray(np.uint8(ldr*255)).save('public/sky/night-backdrop.webp','WEBP',quality=90,method=6)
print(f'exposure factor {factor}, source median {np.median(rgb)}')
