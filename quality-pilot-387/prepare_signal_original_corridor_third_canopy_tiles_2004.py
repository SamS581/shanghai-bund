"""Split the square per-triangle foliage atlas into nine guarded tiles, so
the existing render texture cap does not destroy source detail."""
from pathlib import Path
from PIL import Image
import json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');p=R/'original-corridor-third-canopy-hull-atlas-private.jpg';D=json.load(open(R/'original-corridor-third-canopy-hull-atlas-metrics-private.json'));im=Image.open(p);mask=Image.open(R/'original-corridor-third-canopy-hull-atlas-mask-private.png');w,h=im.size;assert w==h==3264;sz=w//3
for y in range(3):
 for x in range(3):
  b=(x*sz,y*sz,(x+1)*sz,(y+1)*sz);im.crop(b).save(R/f'original-corridor-third-canopy-hull-tile-{y*3+x}-private.jpg',quality=96,subsampling=0);mask.crop(b).save(R/f'original-corridor-third-canopy-hull-tile-{y*3+x}-mask-private.png')
print('nine tiles',sz,'px each')
