"""Independent reference-only visible architecture polygons, declared before
candidate render. Intersect with fixed plane ROI during evaluation."""
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/customs-main-holdouts-667')
# Native 512px independent reference crops; exclude tiny peripheral sky/trees.
polys={'20.3':[(199,231),(324,204),(324,287),(201,299)],'194':[(201,211),(302,231),(301,278),(290,287),(202,289)],'229.2':[(210,220),(289,232),(288,277),(210,279)]}
for k,poly in polys.items():
 m=Image.new('L',(512,512));ImageDraw.Draw(m).polygon(poly,fill=255);m.save(p/(f'customs-main-{k}-visible-mask.png'))
