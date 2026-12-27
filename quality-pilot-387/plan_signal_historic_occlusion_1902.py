"""Training-only source sampling of visible masonry vs foliage around the south-forward historic building."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import binary_erosion,binary_dilation
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-historic-occlusion-1902';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']}
polys={71:[(725,347),(810,248),(876,201),(900,220),(940,206),(975,225),(975,390),(725,390)],73:[(740,332),(829,238),(889,189),(925,210),(978,203),(1000,225),(1000,390),(740,390)],75:[(760,322),(842,226),(920,170),(957,184),(1006,165),(1050,182),(1065,390),(760,390)],77:[(775,315),(857,211),(938,155),(974,169),(1036,143),(1085,158),(1100,390),(775,390)],79:[(800,300),(891,194),(984,128),(1030,146),(1090,100),(1100,390),(800,390)],81:[(830,300),(906,181),(1006,109),(1034,132),(1095,90),(1100,390),(830,390)]}
R={}
for i,poly in polys.items():
 assert cams[i]['role']=='training';im=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'),dtype=np.float32)/255
 p=Image.new('L',(im.shape[1],im.shape[0]));ImageDraw.Draw(p).polygon(poly,fill=255);region=np.asarray(p)>0
 r,g,b=im.transpose(2,0,1);l=im.mean(2);sat=im.max(2)-im.min(2)
 green=((g>r*.99)&(g>b*1.15)&(l<.67))|((r>.75*g)&(r<1.3*g)&(g>1.5*b)&(l<.28))
 # Clear medium/bright neutral stone and glass, away from uncertain green edges and sky; not an exact semantic label.
 stone=region&(l>.27)&(l<.8)&(sat<.29)&~binary_dilation(green,iterations=4)&~((b>r*1.14)&(b>.57))
 stone=binary_erosion(stone,iterations=2)
 foliage=binary_erosion(region&green,iterations=2)
 mask=np.zeros((*l.shape,3),np.uint8);mask[stone]=[210,90,30];mask[foliage]=[10,190,80];blend=np.where((stone|foliage)[...,None],np.uint8(.55*im*255+.45*mask),np.uint8(im*255));Image.fromarray(blend).crop((700,95,1100,400)).save(O/f'{i}-diagnostic-private.png')
 samples=[]
 for typ,a in [('masonry',stone),('foliage',foliage)]:
  yy,xx=np.nonzero(a[::5,::5]);samples.extend([[int(x*5),int(y*5),typ]for x,y in zip(xx,yy)])
 R[str(i)]={'polygon':poly,'masonryPx':int(stone.sum()),'foliagePx':int(foliage.sum()),'samples':samples};print(i,len(samples),stone.sum(),foliage.sum())
(O/'source-occlusion-samples-private.json').write_text(json.dumps(R))
