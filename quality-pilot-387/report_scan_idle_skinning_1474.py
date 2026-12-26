import json
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/assets/hsrd-1438/rig-pilot-1472/idle-skin-1474/actual-idle-1474');d=json.load(open(p/'actual-idle-1474-public.json'));im=Image.new('RGB',(4*320,2*408),'#222');g=ImageDraw.Draw(im)
for q in d['actualFrames']:
 j=q['heading'];i=q['phaseIndex'];a=Image.open(p/f'heading-{j}-phase-{i}.png').convert('RGB');a.thumbnail((320,384));im.paste(a,(i*320,j*408));g.text((i*320+3,j*408+386),f'actual high-detail idle, {q["timeS"]:.2f}s',fill='white')
im.save(p/'actual-idle-1474-comparison-private.jpg',quality=94)
