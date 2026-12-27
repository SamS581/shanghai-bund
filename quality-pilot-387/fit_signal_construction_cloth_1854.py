"""Manually match the visible corners of the actual construction cloth and upper tier.
Training-only observations; independent reserve projections not optimized."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-adjacent-construction-source-1853';O=J/'signal-adjacent-construction-fit-1854';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'construction-cameras-public.json'))['views']}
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
 'clothFrontLeft':{59:(398,326),63:(355,302),67:(336,281),73:(362,270)},
 'clothFrontRight':{59:(680,295),63:(709,276),67:(724,282),73:(704,310),77:(679,331)},
 'upperRoofLeft':{59:(476,228),63:(449,198),67:(420,176),73:(412,168),77:(417,171),81:(429,184)},
 'upperRoofRight':{59:(623,206),63:(626,181),67:(613,176),73:(590,196),77:(566,213),81:(551,230)},
 'firstWindowUpperLeft':{59:(462,275),63:(442,246),67:(426,223),73:(440,221),77:(455,230),81:(478,244)},
 'lastWindowUpperRight':{59:(594,258),63:(606,231),67:(609,223),73:(605,240),77:(596,264)}
}
points={};errors={}
for k,m in marks.items():points[k],errors[k]=fit(m)
for i in [59,63,67,73,77,81,62,69,70]:
 im=Image.open(A/f'{i}-source-private.png').convert('RGB');d=ImageDraw.Draw(im)
 for k,p in points.items():
  x,y=proj(i,p);col='#00ff9c'if 'Roof' in k else '#ffad31';d.ellipse((x-4,y-4,x+4,y+4),outline=col,width=2);d.text((x+7,y+4),k,fill=col)
 im.save(O/f'{i}-cloth-overlay-private.jpg',quality=94)
rep={'limits':'Manual source marks on visually identifiable roof and cloth corners. Window corner hypotheses are separately reported and cannot establish detailed scene accuracy. No holdout points fit.','trainingMarks':marks,'pointsXYZ':{k:v.tolist()for k,v in points.items()},'reprojectionPx':errors,'reserveProjections':{str(i):{k:proj(i,p).tolist()for k,p in points.items()}for i in [62,69,70]}}
(O/'construction-cloth-fit-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep['pointsXYZ'],indent=2));print(json.dumps(errors,indent=2))
