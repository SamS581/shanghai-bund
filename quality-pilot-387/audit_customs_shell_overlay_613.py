"""Visual projection of the measured architectural shell onto original
training crops. Image overlay only, not a reconstruction/render."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');N=p/'customs-north-clock-598';S=p/'customs-south-clock-592';core=json.load(open(S/'tower-shell-fit-611-private.json'))['fit'];lower=json.load(open(S/'lower-shaft-fit-612-private.json'))
def ring(f,y):
 ang=np.deg2rad(f['orientationEastDeg']);E=np.array([np.cos(ang),0,np.sin(ang)]);N=np.array([np.sin(ang),0,-np.cos(ang)]);C=np.array([f['centerXZ'][0],y,f['centerXZ'][1]]);he,hn=f['halfWidthsM'];return np.array([C+E*he*e+N*hn*n for e,n in [(1,1),(1,-1),(-1,-1),(-1,1)]])
def project(V,q):
 X=(V-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;fx,fy,cx,cy=q['intrinsicsNormalized'];w,h=q['imageSize'];return X[:,:2]/X[:,2:]*[fx*w,fy*h]+[cx*w,cy*h]
def draw_shell(draw,q,f,col):
 a=project(ring(f,f['topHeightM']),q);b=project(ring(f,f['bottomHeightM']),q)
 for j in range(4):
  k=(j+1)%4;draw.line([tuple(a[j]),tuple(a[k])],fill=col,width=2);draw.line([tuple(b[j]),tuple(b[k])],fill=col,width=2);draw.line([tuple(a[j]),tuple(b[j])],fill=col,width=2)
o=Image.new('RGB',(900,740),(24,24,24));d=ImageDraw.Draw(o)
for i,(path,z) in enumerate([(N,-20),(N,30),(N,55),(S,175),(S,205),(S,265)]):
 m={a['key']:a for a in json.load(open(path/'manifest.json'))['sources']};q=m['view-'+str(z)];im=Image.open(path/(q['key']+'.jpg')).convert('RGB');draw=ImageDraw.Draw(im);draw_shell(draw,q,core,'#06ff80');draw_shell(draw,q,lower,'#ffb104');im=im.crop((520,500,700,715)).resize((300,350));x=i%3*300;y=i//3*370;o.paste(im,(x,y+20));d.text((x+5,y+3),f'{path.name} {z}',fill='white')
out=S/'tower-611-612-overlay-private.jpg';o.save(out,quality=95)
