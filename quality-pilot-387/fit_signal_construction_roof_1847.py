"""Fit adjacent construction-covered building roof and front cloth edge from native training images.
The actual upper rooftop prism cannot be recovered from two endpoints alone. Use measured endpoints
and an explicitly inferred rear depth/side geometry, validate separate reserve projections."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-guangming-podium-support-1841';O=J/'signal-adjacent-construction-fit-1847';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'podium-support-cameras-public.json'))['views']}
def ray(i,xy):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=f+(xy[0]-(q['W']-1)/2)*r/q['F']-(xy[1]-(q['H']-1)/2)*u/q['F'];v/=np.linalg.norm(v);return C,v,f,r,u,q
def proj(i,p):
 C,_,f,r,u,q=ray(i,[0,0]);d=np.array(p)-C;return np.array([(q['W']-1)/2+q['F']*(d@r)/(d@f),(q['H']-1)/2-q['F']*(d@u)/(d@f)])
def fit(m):
 T=[];U=[]
 for i,xy in m.items():
  C,v,*_=ray(i,xy);t=np.eye(3)-np.outer(v,v);T.append(t);U.append(t@C)
 P=np.linalg.lstsq(sum(T),sum(U),rcond=None)[0];P=least_squares(lambda p: np.concatenate([proj(i,p)-xy for i,xy in m.items()]),P,loss='soft_l1',f_scale=3).x
 return P,{str(i):float(np.linalg.norm(proj(i,P)-xy))for i,xy in m.items()}
marks={
'roofLeft':{59:(686,164),63:(722,114),67:(789,80),73:(850,96),77:(880,122),81:(879,160)},
'roofRight':{59:(843,121),63:(924,60),67:(1031,26),73:(1073,72),77:(1069,122),81:(1033,176)},
# Cloth top left reference is less reliable, partly a different scaffold seam: report uncertainty, do not force plane.
'clothLeftApprox':{59:(631,266),63:(665,223),67:(716,202),73:(811,211),77:(889,230),81:(882,261)},
'clothRightVisible':{59:(913,211),63:(1030,156)},
'lowerSideRoofApprox':{59:(886,161),63:(998,102)}
}
points={};errors={}
for k,m in marks.items():points[k],errors[k]=fit(m)
for i in [59,63,67,73,77,81,62,69,70]:
 im=Image.open(A/f'{i}-source-private.png').convert('RGB');d=ImageDraw.Draw(im)
 for k,p in points.items():
  x,y=proj(i,p);col='#00ff9c'if k.startswith('roof')else '#ffad31';d.ellipse((x-5,y-5,x+5,y+5),outline=col,width=3);d.text((x+7,y+4),k,fill=col)
 im.save(O/f'{i}-construction-overlay-private.jpg',quality=94)
rep={'limits':'Roof upper corners manually observed across six training images, rough scaffold endpoint/side roof hypotheses are less certain and based on only 2 views or mismatches. Reserve projection not fit. No complete building geometry yet.','trainingMarks':marks,'pointsXYZ':{k:v.tolist()for k,v in points.items()},'reprojectionPx':errors,'reserveProjections':{str(i):{k:proj(i,p).tolist()for k,p in points.items()}for i in [62,69,70]}}
(O/'construction-roof-fit-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep['pointsXYZ'],indent=2));print(json.dumps(errors,indent=2))
