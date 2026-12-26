"""Private actual render comparison. Reference photo left; selected prior
and candidate rendered views. All render previews RGB-only OIDN, raw kept.
"""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-existing-towers-1684';W,H=540,360;d=Image.new('RGB',(W*3,(H+38)*3),(22,24,28));dr=ImageDraw.Draw(d);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
for r,i in enumerate([65,70]):
 paths=[J/'signal-west-native-facade-1674'/f'source{i}-west-photo-private.jpg',J/'signal-covered-facade-edge-1681'/f'source{i}-covered-edge-oidn-rgb-preview.png',O/f'source{i}-full-oidn-rgb-preview.png']
 for c,(p,t) in enumerate(zip(paths,[f'Actual source {i}', 'CP826 prior render', 'Combined physical candidate'])):
  d.paste(Image.open(p).convert('RGB').resize((W,H)),(c*W,r*(H+38)+38));dr.text((c*W+10,r*(H+38)+9),t,font=font,fill='white')
for c,(p,t) in enumerate([(J/'signal-covered-facade-edge-1681/walk-covered-edge-oidn-rgb-preview.png','Prior walking height'),(O/'walk-full-oidn-rgb-preview.png','Candidate walking height'),(O/'walk-translated-full-oidn-rgb-preview.png','Candidate translated 4 m')]):
 d.paste(Image.open(p).convert('RGB').resize((W,H)),(c*W,2*(H+38)+38));dr.text((c*W+10,2*(H+38)+9),t,font=font,fill='white')
d.save(O/'combined-context-proof-private.jpg',quality=91)
