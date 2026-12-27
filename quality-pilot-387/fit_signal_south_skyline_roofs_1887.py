"""Triangulate visually distinctive far skyline roof landmarks from nine training views.
Coordinate estimates come from calibrated rays; reserve photographs used only for projected review."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-south-far-source-1885';O=J/'signal-south-far-roof-fit-1887';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'south-far-cameras-public.json'))['views']}
def ray(i,xy):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=f+(xy[0]-(q['W']-1)/2)*r/q['F']-(xy[1]-(q['H']-1)/2)*u/q['F'];v/=np.linalg.norm(v);return C,v,f,r,u,q
def proj(i,p):
 C,_,f,r,u,q=ray(i,[0,0]);d=np.array(p)-C;return np.array([(q['W']-1)/2+q['F']*(d@r)/(d@f),(q['H']-1)/2-q['F']*(d@u)/(d@f)])
def fit(m):
 T=[];U=[]
 for i,xy in m.items():
  C,v,*_=ray(i,xy);t=np.eye(3)-np.outer(v,v);T.append(t);U.append(t@C)
 P=np.linalg.lstsq(sum(T),sum(U),rcond=None)[0];P=least_squares(lambda p: np.concatenate([proj(i,p)-xy for i,xy in m.items()]),P,loss='soft_l1',f_scale=2.5).x
 return P,{str(i):float(np.linalg.norm(proj(i,P)-xy))for i,xy in m.items()}
# Top points: distinctive blue flat roof, slim tan tower, dark flat, several stepped crown forms, distant solitary tower.
marks={
 'blueFlatLeft':{44:(250,246),50:(230,246),55:(214,246),59:(196,240),73:(147,245),79:(113,241),83:(101,244),88:(85,242)},
 'blueFlatRight':{44:(278,246),50:(260,246),55:(245,246),59:(226,240),73:(180,245),79:(149,241),83:(135,244),88:(124,242)},
 'slimTanTop':{44:(440,287),50:(433,290),55:(422,289),59:(412,287),67:(392,289),73:(387,292),79:(374,292),83:(365,293),88:(357,293)},
 'darkSlabLeft':{44:(521,290),50:(509,291),55:(503,293),59:(492,288),67:(471,290),73:(469,292),79:(456,292),83:(446,293),88:(443,293)},
 'darkSlabRight':{44:(550,290),50:(538,291),55:(531,293),59:(524,288),67:(502,290),73:(500,292),79:(488,292),83:(479,293),88:(476,293)},
 'centralCrownApex':{44:(599,275),50:(588,277),55:(583,280),59:(580,278),67:(566,280),73:(565,280),79:(557,281),83:(548,281),88:(547,280)},
 'greenCrownApex':{44:(643,289),50:(637,291),55:(633,292),59:(628,292),73:(614,294),79:(610,295),83:(602,296),88:(600,296)},
 'narrowCrownApex':{44:(677,302),50:(669,303),55:(665,305),59:(661,302),67:(655,304),73:(651,307),79:(647,307),83:(640,308),88:(637,308)},
 'pairedCrownApex':{44:(736,307),50:(738,310),55:(736,311),59:(733,310),67:(729,312),73:(725,314),79:(719,314),83:(716,315),88:(715,314)},
 'wideCapApex':{44:(805,299),50:(805,302),55:(800,304),59:(797,303),67:(792,303),73:(790,305),79:(784,306),83:(785,306),88:(784,306)},
 'isolatedSlab':{44:(909,308),50:(905,309),55:(900,311),59:(900,310),67:(894,311),73:(888,313),79:(891,315),83:(892,316),88:(891,315)},
 'rightTowerLeft':{44:(1000,249),50:(994,248),55:(987,248),59:(986,245),67:(968,247),73:(967,247),79:(967,243),83:(963,241),88:(964,236)},
 'rightTowerRight':{44:(1031,249),50:(1025,248),55:(1019,248),59:(1018,245),67:(999,247),73:(999,247),79:(1000,243),83:(997,241),88:(999,236)}
}
pts={};errs={}
for k,m in marks.items():pts[k],errs[k]=fit(m)
rsv=[48,64,74,82,84]
for i in list(cams):
 im=Image.open(A/f'{i}-source-private.png').convert('RGB');d=ImageDraw.Draw(im)
 for k,p in pts.items():
  x,y=proj(i,p);col='#00ff9c'if np.median(list(errs[k].values()))<3.5 else '#ff453b';d.ellipse((x-3,y-3,x+3,y+3),outline=col,width=2);d.text((x+5,y+3),k,fill=col)
 im.save(O/f'{i}-roof-overlay-private.jpg',quality=92)
rep={'limits':'Approximate manual far roof landmarks across nine training views. Distal geometry uncertainty from source pose/blur; paired flat endpoints more reliable than repetitive roof centers. Reserve projections only not fitted.','trainingMarks':marks,'pointsXYZ':{k:v.tolist()for k,v in pts.items()},'reprojectionPx':errs,'reserveProjections':{str(i):{k:proj(i,p).tolist()for k,p in pts.items()}for i in rsv}}
(O/'south-far-roof-fit-public.json').write_text(json.dumps(rep,indent=2))
for k,p in pts.items():print(k,np.round(p,2),'median',round(float(np.median(list(errs[k].values()))),2),'max',round(max(errs[k].values()),2))
