"""CC0 DvTor8303, Shanghai Bund from Huangpu River, 17 April 2026.
Preserve current warm dome and clock illumination rather than 2014 overexposure."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFilter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/heritage-night-public-references');src=Image.open(R/'bund-2026-dvtor8303.jpg').convert('RGB');w,h=src.size;s=w/1100
def scale(p):return tuple(round(a*s)for a in p)
for kind,pts in [('dome',[(145,202),(161,201),(167,205),(162,210),(171,215),(178,221),(181,231),(178,238),(135,238),(129,230),(135,218),(143,211),(145,208)]),('clock',[(270,177),(294,177),(300,181),(301,200),(305,205),(307,228),(300,232),(266,231),(262,224),(264,205),(269,199)])]:
 a=Image.new('L',src.size);d=ImageDraw.Draw(a);d.polygon([scale(p)for p in pts],fill=255)
 if kind=='clock':
  for b in [(270,183,283,198),(288,183,301,199)]:d.ellipse(scale(b),fill=0)
 a=a.filter(ImageFilter.GaussianBlur(radius=1.15*s));o=src.copy();o.putalpha(a);o.save(R/f'hsbc-customs-{kind}-contemporary-appearance.png')
