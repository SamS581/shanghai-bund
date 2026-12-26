import json
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/route-native-canopy-1410/leaf-clusters-1452/actual-isolated');D=json.load(open(p/'actual-isolated-1452-public.json'));im=Image.new('RGB',(1536,1064),'#222');g=ImageDraw.Draw(im)
for q in D['rows']:
 i=('sparse','medium','dense').index(q['style']);j=q['headingIndex'];a=Image.open(p/(q['style']+'-'+str(j)+'.png')).convert('RGB');im.paste(a,(i*512,j*532));g.text((i*512+4,j*532+513),f'{q["style"]} {q["leafCount"]} branch-linked leaves | actual physical render',fill='white')
im.save(p/'actual-leaf-cluster-comparison-1452-private.jpg',quality=94)
