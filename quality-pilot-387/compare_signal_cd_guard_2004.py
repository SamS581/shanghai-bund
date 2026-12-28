"""Private source projections at frozen calibrated cameras and actual
rendered diagnostic comparisons. No source pixels in public report."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');rot=Q['R'];cams=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text())
def project(i,name,w,h):
 c=next(x for x in json.loads((R/name).read_text()) if int(x['row'])==i);W=int(c['principal'][0]*2);H=int(c['principal'][1]*2);f=c['focalPx'];u,v=np.meshgrid((np.arange(w)+.5)*W/w,(np.arange(h)+.5)*H/h);q=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1)@np.array(c['cameraFrame']);q/=np.linalg.norm(q,axis=-1,keepdims=True)
 l=q@rot[i];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.array(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=(theta/(2*np.pi)+.5)*ww-.5;y=np.clip((.5-e/np.pi)*hh-.5,0,hh-1)
 x0=np.floor(x).astype(int);y0=np.floor(y).astype(int);dx=x-x0;dy=y-y0;x1=(x0+1)%ww;x0%=ww;y1=np.minimum(y0+1,hh-1)
 k=(im[y0,x0]*(1-dx)[...,None]*(1-dy)[...,None]+im[y1,x0]*(1-dx)[...,None]*dy[...,None]+im[y0,x1]*dx[...,None]*(1-dy)[...,None]+im[y1,x1]*dx[...,None]*dy[...,None])
 return Image.fromarray(np.clip(np.round(k),0,255).astype('uint8'),'RGB')
for i,box in [(57,(210,190,620,405)),(60,(230,180,640,405))]:
 im=project(i,'cd-straight-guard-source-camera-private.json',800,560).crop(box);im.save(R/f'cd-straight-{i}-source-private.png')
for i in [57,64]:
 im=project(i,'mid-right-pier-native-source-camera-private.json',440,440);im.save(R/f'mid-right-pier-{i}-source-private.png')
def proof(prefix,rows,out):
 ims=[]
 for i in rows:
  row=[Image.open(R/f'{prefix}-{i}-{k}-private.png').convert('RGB') for k in ['source','prior','candidate']];ims.append(row)
 w=max(x.width for row in ims for x in row);h=max(x.height for row in ims for x in row);P=Image.new('RGB',(3*w, len(rows)*(h+28)), '#222');D=ImageDraw.Draw(P)
 for j,row in enumerate(ims):
  for k,im in enumerate(row):
   P.paste(im,(k*w,j*(h+28)+28));D.text((k*w+5,j*(h+28)+6),(['Independent photo','Prior physical render','Diagnostic candidate'][k]),fill='white')
 P.save(out,quality=93)
proof('cd-straight',[57,60],R/'CP1067-cd-measured-guard-comparison-private.jpg')
if (R/'mid-right-pier-64-candidate-private.png').exists():proof('mid-right-pier',[57,64],R/'CP1067-right-pier-comparison-private.jpg')
