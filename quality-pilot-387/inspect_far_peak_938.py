from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
d=Path('quality-pilot-387/west-far-towers-937')
M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']}
targets={'gold':np.array([-762.,137.,229.]),'green':np.array([-641.,130.,189.])}
for name,X in targets.items():
 out=Image.new('RGB',(1440,220*((len(M)+5)//6)),'#1a1a1a');dr=ImageDraw.Draw(out);pred={}
 for i,(k,q) in enumerate(M.items()):
  v=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;u=v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2;pred[k]=u.tolist();x0=int(round(u[0]))-60;y0=int(round(u[1]))-45
  im=Image.open(d/f'view-{k}.jpg').crop((x0,y0,x0+120,y0+100)).resize((240,200));x=i%6*240;y=i//6*220;out.paste(im,(x,y+20));dr.text((x+3,y+2),f'{k}: {x0},{y0}',fill='white');dr.line((x+115,y+110,x+125,y+110),fill='lime');dr.line((x+120,y+105,x+120,y+115),fill='lime')
 out.save(d/f'{name}-predicted-938-private.jpg',quality=94);(d/f'{name}-predicted-938-private.json').write_text(json.dumps(pred,indent=2))
