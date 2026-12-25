"""Frozen building-only region on original west whole-panorama holdout.
Mask defined before candidate render. Avoid sky, road and pedestrians."""
from PIL import Image,ImageDraw
from pathlib import Path
import numpy as np
p=Path('quality-pilot-387');out=p/'west-qa-459';out.mkdir(exist_ok=True)
im=Image.new('L',(768,768));d=ImageDraw.Draw(im)
for poly in [[(1,228),(112,231),(126,259),(126,336),(1,341)],[(183,282),(327,278),(329,350),(180,350)],[(383,231),(511,221),(527,201),(608,205),(624,229),(766,223),(766,330),(634,349),(386,347)],[(525,181),(546,155),(574,151),(599,174),(610,203),(531,203)]]:
 d.polygon(poly,fill=255)
a=np.asarray(im);b=np.asarray(Image.open(p/'west-static-mask.png').convert('L'));Image.fromarray(np.minimum(a,b)).save(out/'frozen-building-mask.png');print('predeclared whole-photo architecture pixels',int((np.minimum(a,b)>127).sum()))
