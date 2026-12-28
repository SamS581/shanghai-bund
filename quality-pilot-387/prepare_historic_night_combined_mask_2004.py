"""CC0 Hermann Luyken source: bounded dome and clock tower appearance masks.
A mask restricts source use to photographed masonry, not sky or unrelated
structures. Real clock dial geometry and existing dial materials are retained."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFilter
import numpy as np
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/heritage-night-public-references')
src=Image.open(R/'hsbc-customs-2014-luyken.jpg').convert('RGB');w,h=src.size;s=w/1100
def scale(p):return tuple(round(a*s) for a in p)
def poly(a,pts):ImageDraw.Draw(a).polygon([scale(p)for p in pts],fill=255)
for kind in ('dome','clock'):
 a=Image.new('L',src.size)
 if kind=='dome':
  poly(a,[(358,280),(367,275),(416,275),(427,281),(417,291),(416,297),(440,307),(457,323),(466,341),(463,353),(449,358),(335,358),(317,350),(324,333),(339,312),(363,299),(365,291)])
 else:
  poly(a,[(723,279),(775,270),(813,282),(814,347),(827,357),(824,417),(797,423),(730,418),(715,408),(717,361),(725,350)])
  draw=ImageDraw.Draw(a)
  for b in [(733,289,777,338),(787,289,812,340)]:draw.ellipse(scale(b),fill=0)
 a=a.filter(ImageFilter.GaussianBlur(radius=3*s));rgba=src.copy();rgba.putalpha(a);rgba.save(R/f'hsbc-customs-{kind}-night-appearance.png')
