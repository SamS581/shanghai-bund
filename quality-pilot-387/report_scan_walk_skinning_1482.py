import json,os
from pathlib import Path
from PIL import Image,ImageDraw
v=int(os.environ.get('BUND_GAIT_VARIANT','1480'));p=Path(f'quality-pilot-387/assets/hsrd-1438/rig-pilot-1472/idle-skin-1474/walk-ik-{v}/actual-walk-{v}');d=json.load(open(p/f'actual-walk-{v}-public.json'));im=Image.new('RGB',(4*320,2*408),'#222');g=ImageDraw.Draw(im)
for q in d['actualFrames']:
 j=q['heading'];i=q['phaseIndex'];a=Image.open(p/f'heading-{j}-phase-{i}.png').convert('RGB');a.thumbnail((320,384));im.paste(a,(i*320,j*408));g.text((i*320+3,j*408+386),f'actual high-detail walk, {q["timeS"]:.2f}s',fill='white')
im.save(p/f'actual-walk-{v}-comparison-private.jpg',quality=94)
