"""Source-only visual overlay of the existing approximate tree rows,
including projected heights. Distinguish actual observed ornamental
crowns and unsupported duplicated rows before editing."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'south-plaza-tree-audit-876';M={q['key']:q for q in json.load(open(p/'south-plaza-structure-856/manifest-private.json'))['sources']};rows=json.load(open(d/'objects-private.json'))
R=[q for q in rows if 'roadside botanical tree' in q['name'] and 155<=q['locationWorldM'][2]<=280]
def project(q,P):
 P=np.asarray(P);v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;return v[...,:2]/v[...,2:3]*q['focalPx']+np.array(q['imageSize'])/2
out=Image.new('RGB',(1728,1550),'#111111');g=ImageDraw.Draw(out)
for i,z in enumerate([175,183,191,199,207,215,223,231,239]):
 k=f'view-{z}';q=M[k];im=Image.open(p/'south-plaza-structure-856'/f'{k}.jpg').convert('RGB');dd=ImageDraw.Draw(im)
 for row in R:
  C=np.array(row['locationWorldM']);pts=np.array([C+[0,h,0] for h in [0,2,4,6,8]])
  uv=project(q,pts)
  if uv[:,0].min()<0 or uv[:,0].max()>1152 or uv[0,1]<200 or uv[0,1]>750:continue
  n=row['name'].split('.')[-1] if '.' in row['name'] else '000';label=('D' if 'deeper' in row['name'] else 'F')+n
  col='#ffbb00' if 'deeper' in row['name'] else '#32e6ff'
  dd.line([tuple(uv[0]),tuple(uv[-1])],fill=col,width=2)
  for j,a in enumerate(uv):
   dd.ellipse((a[0]-2,a[1]-2,a[0]+2,a[1]+2),fill=col)
  dd.text((uv[-1,0]+3,uv[-1,1]-6),label,fill=col,stroke_width=1,stroke_fill='black')
 im=im.crop((0,270,1152,635)).resize((576,183));x=i%3*576;y=i//3*500;out.paste(im,(x,y+25));g.text((x+5,y+5),f'{z} m training • cyan front row / orange deeper row • dots 0,2,4,6,8 m',fill='white')
out=out.crop((0,0,1728,1210));out.save(d/'tree-row-projection-878-proof-private.jpg',quality=95)
