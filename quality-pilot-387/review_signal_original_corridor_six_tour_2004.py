"""Private actual walking-view contact sheet. No synthetic image selection;
raw and separately denoised render rows clearly labeled."""
import sys
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
time=sys.argv[1] if len(sys.argv)>1 else 'dusk'
P=sorted(R.glob(f'original-corridor-*-{time}-tour-*-native-actual-private.png'))
P=[p for p in P if 'denoised' not in p.name]
assert P
out=Image.new('RGB',(960,340*((len(P)+1)//2)),'#202020');d=ImageDraw.Draw(out)
for i,p in enumerate(P):
 parts=p.name.split('-');im=Image.open(p).convert('RGB');im.thumbnail((480,320))
 x=(i%2)*480;y=(i//2)*340;out.paste(im,(x,y+20));d.text((x+4,y+3),f'{parts[2]} | {time} | 1.65 m actual raw | {parts[5]}',fill='white')
out.save(R/f'original-corridor-six-{time}-actual-tour-review-private.jpg',quality=92)
print(len(P),'actual raw walking views')
