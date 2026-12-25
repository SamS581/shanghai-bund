"""Actual training-photo overlay, not a render. Show both fitted cap/pier
volumes and center wall visible front corners; actual measured geometry
from 631/632 and source coordinates."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');S=p/'customs-south-clock-592';N=p/'customs-north-clock-598'
r=json.load(open(S/'podium-fit-631-private.json'));w=json.load(open(S/'podium-wall-fit-632-private.json'))
a=np.deg2rad(r['orientationEastDeg']);E=np.array([np.cos(a),0,np.sin(a)]);Nw=np.array([np.sin(a),0,-np.cos(a)])
def proj(X,q):
 v=(np.array(X)-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;fx,fy,cx,cy=q['intrinsicsNormalized'];W,H=q['imageSize'];return v[:,:2]/v[:,2:]*[W*fx,H*fy]+[W*cx,H*cy]
def draw_box(dr,q,center):
 C=np.array([center[0],0,center[1]]);a=r['capHalfDepthM'];b=r['capHalfWidthM']
 for y in [r['capTopHeightM'],r['plinthBaseHeightM']]:
  X=[C+i*a*E+j*b*Nw+[0,y,0] for i,j in [(1,1),(1,-1),(-1,-1),(-1,1),(1,1)]]
  dr.line([tuple(x) for x in proj(X,q)],fill='#ffbb08',width=2)
 for i,j in [(1,1),(1,-1),(-1,-1),(-1,1)]:
  X=[C+i*a*E+j*b*Nw+[0,y,0] for y in [r['capTopHeightM'],r['plinthBaseHeightM']]];dr.line([tuple(x) for x in proj(X,q)],fill='#ffbb08',width=2)
o=Image.new('RGB',(1000,690),(20,20,20));d=ImageDraw.Draw(o)
for i,(P,z) in enumerate([(N,-20),(N,55),(N,90),(N,100),(S,155),(S,205)]):
 Q={int(q['key'].replace('view-','')):q for q in json.load(open(P/'manifest.json'))['sources']};q=Q[z];im=Image.open(P/(q['key']+'.jpg')).convert('RGB');dr=ImageDraw.Draw(im)
 for k in ['northCenterXZ','southCenterXZ']:draw_box(dr,q,r[k])
 corners=[w['corners'][k] for k in ['s-top','n-top','n-bot','s-bot','s-top']];dr.line([tuple(x) for x in proj(corners,q)],fill='#19ff87',width=2)
 a=im.crop((500,630,710,750)).resize((320,270));x=i%3*333;y=i//3*345;o.paste(a,(x,y+20));d.text((x+5,y+3),f'{P.name} {z}',fill='white')
o.save(S/'podium-fit-631-632-overlay-private.jpg',quality=95)
