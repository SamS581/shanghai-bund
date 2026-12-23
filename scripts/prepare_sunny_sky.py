"""Convert the CC0 Kloppenheim 03 pure-sky 1K HDR to a compact sky pair."""
from pathlib import Path
import numpy as np, math, sys
from PIL import Image
exec(Path('scripts/prepare_sky.py').read_text().split('rgb=decode(sys.argv[1])')[0])
rgb=decode(sys.argv[1])
h,w,_=rgb.shape
y,x=np.unravel_index(np.argmax(rgb.max(axis=2)),(h,w))
theta=((x+.5)/w-.5)*2*math.pi;elevation=math.pi*(.5-(y+.5)/h)
sun=[math.cos(theta)*math.cos(elevation),math.sin(elevation),math.sin(theta)*math.cos(elevation)]
print('Brightest sky direction (approximate equirectangular):',sun,'pixel',(x,y))
rgb=rgb/max(float(np.median(rgb[:h//2])),1e-6)*.6
# Cap extreme sun values in the environment; directional light supplies shadows.
env=np.clip(rgb,0,8).reshape(128,4,256,4,3).mean(axis=(1,3))
encode(env,'public/sky/sunny.hdr')
ldr=np.clip(rgb/(rgb+.48),0,1)**(1/2.2)
Image.fromarray(np.uint8(ldr*255)).save('public/sky/sunny.webp','WEBP',quality=88,method=6)
