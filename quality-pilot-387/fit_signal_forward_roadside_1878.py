"""Manually match the visible corners of the actual construction cloth and upper tier.
Training-only observations; independent reserve projections not optimized."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-forward-roadside-fit-1878';O.mkdir(exist_ok=True)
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
 'M1Top':{73:(795,439),75:(964,441)},
 'M1Base':{73:(799,528),75:(976,565)},
 'M2Top':{75:(696,444),77:(721,443),79:(835,435),81:(908,429)},
 'M2Base':{75:(700,506),77:(725,517),79:(843,543),81:(916,575)},
 'M3Top':{79:(605,446),81:(600,445),83:(618,445),86:(665,443)},
 'M3Base':{79:(607,497),81:(603,502),83:(619,510),86:(667,524)},
 'TreeVisibleTrunkApprox':{75:(779,511),77:(888,538),79:(973,585)}
}
points={};errors={}
for k,m in marks.items():points[k],errors[k]=fit(m)
for i in [73,74,75,76,77,78,79,80,81,82,83,84,86,88]:
 im=Image.open(A/f'{i}-source-private.png').convert('RGB');d=ImageDraw.Draw(im)
 for k,p in points.items():
  x,y=proj(i,p);col='#00ff9c'if 'Roof' in k else '#ffad31';d.ellipse((x-4,y-4,x+4,y+4),outline=col,width=2);d.text((x+7,y+4),k,fill=col)
 im.save(O/f'{i}-roadside-overlay-private.jpg',quality=94)
rep={'limits':'Manual visible roadside mast upper and base landmarks; the tree trunk correspondence is tentative. Reject high-error matching variants, use independently projected reserves. No exact vegetation location claimed without further evidence.','trainingMarks':marks,'pointsXYZ':{k:v.tolist()for k,v in points.items()},'reprojectionPx':errors,'reserveProjections':{str(i):{k:proj(i,p).tolist()for k,p in points.items()}for i in [74,76,78,80,82,84]}}
(O/'forward-roadside-fit-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep['pointsXYZ'],indent=2));print(json.dumps(errors,indent=2))
