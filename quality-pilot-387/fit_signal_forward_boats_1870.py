"""Manually match the visible corners of the actual construction cloth and upper tier.
Training-only observations; independent reserve projections not optimized."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-forward-boats-fit-1870';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']}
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
 'outerBoatBowTip':{75:(108,548),77:(69,552),79:(13,568)},
 'outerBoatOrangeRoofLeft':{75:(133,504),77:(102,511),79:(53,519)},
 'outerBoatWindshieldLeft':{75:(122,525),77:(83,531),79:(31,540)},
 'outerBoatWindshieldRight':{75:(158,524),77:(123,530),79:(76,540)},
 'innerFloatingFrontLeft':{75:(211,520),77:(181,522),79:(144,542),81:(94,550)},
 'innerFloatingFrontWindowLeft':{75:(242,525),77:(216,533),79:(183,542),81:(136,555)},
 'innerFloatingFrontWindowRight':{75:(275,527),77:(250,534),79:(222,543),81:(183,559)},
 'innerFloatingRoofLongEdge':{75:(271,511),77:(250,516),79:(222,525),81:(194,533)}
}
points={};errors={}
for k,m in marks.items():points[k],errors[k]=fit(m)
for i in [75,77,79,81,83,86,88,80,82,84]:
 im=Image.open(A/f'{i}-source-private.png').convert('RGB');d=ImageDraw.Draw(im)
 for k,p in points.items():
  x,y=proj(i,p);col='#00ff9c'if 'Roof' in k else '#ffad31';d.ellipse((x-4,y-4,x+4,y+4),outline=col,width=2);d.text((x+7,y+4),k,fill=col)
 im.save(O/f'{i}-boats-overlay-private.jpg',quality=94)
rep={'limits':'Training-only rough source landmarks of moored visual scenery, no operational boating model. Boats can move and some potential correspondences uncertain; verify before building. Reserved rows80/82/84 excluded.','trainingMarks':marks,'pointsXYZ':{k:v.tolist()for k,v in points.items()},'reprojectionPx':errors,'reserveProjections':{str(i):{k:proj(i,p).tolist()for k,p in points.items()}for i in [80,82,84]}}
(O/'forward-boats-fit-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep['pointsXYZ'],indent=2));print(json.dumps(errors,indent=2))
