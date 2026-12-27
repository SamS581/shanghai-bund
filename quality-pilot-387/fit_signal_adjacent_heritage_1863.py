"""Manually match the visible corners of the actual construction cloth and upper tier.
Training-only observations; independent reserve projections not optimized."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-adjacent-heritage-source-1860';O=J/'signal-adjacent-heritage-fit-1863';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'heritage-cameras-public.json'))['views']}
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
 'mainGableApex':{59:(533,332),63:(522,325),67:(509,328),73:(512,341),77:(501,350)},
 'mainGableLeft':{59:(454,353),63:(432,345),67:(423,349),73:(445,354),77:(453,365)},
 'mainGableRight':{59:(614,354),63:(601,355),67:(572,365),73:(557,370),77:(537,374)},
 'frontLeftCornice':{59:(297,381),63:(249,360),67:(257,343)},
 'frontRightCornice':{59:(719,390),63:(697,398),67:(643,411),73:(608,413)},
 'rearWhiteGableApex':{59:(420,335),63:(372,319),67:(349,310),73:(369,316)},
 'domeTop':{59:(829,372),63:(783,387),67:(700,397),73:(638,394)},
 'domeBaseLeft':{59:(790,405),63:(748,415),67:(675,420),73:(615,419)},
 'domeBaseRight':{59:(870,405),63:(821,415),67:(723,420),73:(662,419)}
}
points={};errors={}
for k,m in marks.items():points[k],errors[k]=fit(m)
for i in [59,63,67,73,77,81,62,69,70]:
 im=Image.open(A/f'{i}-source-private.png').convert('RGB');d=ImageDraw.Draw(im)
 for k,p in points.items():
  x,y=proj(i,p);col='#00ff9c'if 'Roof' in k else '#ffad31';d.ellipse((x-4,y-4,x+4,y+4),outline=col,width=2);d.text((x+7,y+4),k,fill=col)
 im.save(O/f'{i}-heritage-overlay-private.jpg',quality=94)
rep={'limits':'Approximate manually matched existing heritage gable, cornice and distant dome landmarks. No reserve observations optimized. Dome rim endpoints may be different silhouette extrema, not fixed world features; do not treat as measured.','trainingMarks':marks,'pointsXYZ':{k:v.tolist()for k,v in points.items()},'reprojectionPx':errors,'reserveProjections':{str(i):{k:proj(i,p).tolist()for k,p in points.items()}for i in [62,69,70]}}
(O/'heritage-fit-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep['pointsXYZ'],indent=2));print(json.dumps(errors,indent=2))
