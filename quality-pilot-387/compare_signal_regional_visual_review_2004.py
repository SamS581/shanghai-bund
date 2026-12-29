"""Label source, raw prior/raw candidate, and optional separate denoised
review images. These are actual render files. Never replace raw evidence."""
from pathlib import Path
from PIL import Image,ImageDraw
import argparse
p=argparse.ArgumentParser();p.add_argument('prior');p.add_argument('candidate');p.add_argument('rows',nargs='+',type=int);p.add_argument('--no-crowd',action='store_true');a=p.parse_args()
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');suf='no-crowd-actual' if a.no_crowd else 'actual';W=450;H=225;sheet=Image.new('RGB',(W*4,(H+25)*len(a.rows)),'#1c1c1c');d=ImageDraw.Draw(sheet)
for j,i in enumerate(a.rows):
 ns=[f'original-corridor-third-west-{i}-holdout-source-private.jpg',f'original-corridor-third-west-{a.prior}-{i}-{suf}-private.png',f'original-corridor-third-west-{a.candidate}-{i}-{suf}-private.png',f'original-corridor-third-west-{a.candidate}-{i}-{suf}-private-oidn-visual.png']
 labels=['Independent photo','Prior physical raw render','Candidate raw render','Candidate visual review (OIDN)']
 for k,(n,lab) in enumerate(zip(ns,labels)):
  p=R/n
  if not p.exists():continue
  im=Image.open(p).convert('RGB');im=im.resize((W,H));sheet.paste(im,(k*W,j*(H+25)+24));d.text((k*W+5,j*(H+25)+5),f'Row {i}: {lab}',fill='white')
p=R/f'original-corridor-third-west-{a.candidate}-visual-review-private.jpg';sheet.save(p,quality=95);print(p)
