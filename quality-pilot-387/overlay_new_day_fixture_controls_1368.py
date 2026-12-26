"""Visualize actual metric candidate 1351 camera poses versus known physical
lamp/cap/landmark positions on all eleven newly acquired TRAIN views. These
are projected geometry overlays, not a render or newly measured points."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/day-coverage-1342/sfm-1349';o=d/'fixture-audit-1368';o.mkdir(exist_ok=True);Q=json.load(open(d/'prior-bundle-poses-1351-private.json'))['poses'];L={q['name']:q for q in json.load(open(p/'rail-lamp-anchors-497.json'))};H={q['lampAnchor']:q['height'] for q in json.load(open(p/'lamp-pier-493-scene-report.json'))['supportSizes']}
P=[];n=[]
for k in range(42):
 key='lamp pole' if k==0 else f'lamp pole.{k:03d}'
 if key not in L or key not in H:continue
 a,b=np.asarray(L[key]['lo']),np.asarray(L[key]['hi']);x=(a[0]+b[0])/2;z=-(a[1]+b[1])/2
 if 80<=z<=160:P.extend([[x,b[2]+.39,z],[x,a[2]+H[key],z]]);n.extend([str(k)+'t',str(k)+'b'])
P=np.array(P);rows=[]
for name,q in Q.items():
 if not name.startswith('wp/new-'):continue
 im=Image.open(d/'images'/name).convert('RGB').resize((768,576));dr=ImageDraw.Draw(im);C=np.asarray(q['C']);R=np.asarray(q['R']);K=np.asarray(q['Knormalized'])*[768,576,768,576];k1,k2=q['radial'];a=(P-C)@R.T;v=a[:,:2]/np.maximum(a[:,2,None],.01);r2=(v*v).sum(1);v*=1+k1*r2[:,None]+k2*r2[:,None]**2;uv=v*K[:2]+K[2:];Q0=[]
 for tag,q0,z in zip(n,uv,a[:,2]):
  x,y=q0
  if z<2 or not 3<x<765 or not 3<y<573:continue
  col='cyan' if tag.endswith('t') else 'yellow';dr.ellipse((x-3,y-3,x+3,y+3),outline=col,width=2);dr.text((x+5,y-9),tag,fill=col);Q0.append({'tag':tag,'pixel768':q0.tolist(),'cameraDepthM':float(z)})
 im.save(o/(Path(name).stem+'-1368-private.jpg'),quality=94);rows.append({'name':name,'projectedControls':Q0})
(o/'controls-1368-private.json').write_text(json.dumps(rows,indent=2));print('actual training overlays',len(rows),flush=True)
