"""Overlay actual current cap and mapped lower podium outline against native train captures."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-guangming-podium-support-1841';S=J/'signal-guangming-support-audit-1835'
a=json.load(open(S/'used-face-audit-private.json'));q=a['1791 connected crown and podium cap'];K=np.array([p['xyz'][0]for p in q['selectedFaces'][:6]])[:,[0,2]]
P=np.array(json.load(open(J/'signal-south-guangming-1768/guangming-context-public.json'))['actual_polygon_xz'])
def project(p,q):
 c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=np.array(p)-c;d=v@f
 return np.stack([(q['W']-1)/2+q['F']*(v@r)/d,(q['H']-1)/2-q['F']*(v@u)/d],-1)
rep=[]
for q in json.load(open(O/'podium-support-cameras-public.json'))['views']:
 row=q['row'];im=Image.open(O/f'{row}-source-private.png').convert('RGB');d=ImageDraw.Draw(im);records={}
 for name,points,y,col in [('cap',K,24.5,'#f7a828'),('lowCap',K,22.9,'#d92cfa'),('oldPodium',P,24.6,'#00e7f5')]:
  V=np.c_[points[:,0],np.ones(len(points))*y,points[:,1]];xy=project(V,q);records[name]=xy.tolist();d.line([tuple(x)for x in xy]+[tuple(xy[0])],fill=col,width=3)
  if name!='lowCap':
   for i,p in enumerate(xy):
    d.ellipse((p[0]-4,p[1]-4,p[0]+4,p[1]+4),fill=col);d.text((p[0]+5,p[1]+4),f'{name[0]}{i}',fill=col)
 im.save(O/f'{row}-cap-overlay-private.jpg',quality=94);rep.append({'row':row,'role':q['role'],'projected':records})
(O/'podium-current-overlay-public.json').write_text(json.dumps({'limits':'Existing modeled cap and mapped podium outline, projected from prior calibrated pose. No new source fit.','capXZ':K.tolist(),'oldPodiumXZ':P.tolist(),'views':rep},indent=2))
