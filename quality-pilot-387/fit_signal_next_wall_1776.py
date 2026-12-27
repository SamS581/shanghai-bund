"""Fit a physically bounded next stone parapet segment; independent whole-photo reserve tests."""
from pathlib import Path
from scipy.optimize import least_squares
import numpy as np,json
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-parapet-next-1773';cams={q['row']:q for q in json.load(open(D/'parapet-camera-public.json'))['views']};fit=json.load(open(D/'next-plinth-fit-public.json'));anchor=np.array(fit['features']['frontRightCap']['worldXYZ'])
# Visible front edge immediately below coping, and base at pavement, from source training only.
top={81:[[400,613],[600,635],[800,657],[1050,685]],83:[[400,679],[600,685],[800,690],[1050,697]],84:[[500,654],[750,653],[1050,651]],86:[[750,646],[850,641],[1050,632]]}
base={81:[[400,664],[600,686],[800,710],[1050,751]],83:[[400,748],[600,750],[800,760],[1050,768]],84:[[500,716],[750,717],[1050,715]],86:[[750,710],[850,703],[1050,692]]}
# Independently annotated reserve edges, not included in least-squares.
reserve={82:[[300,625],[500,646],[850,679]],85:[[650,644],[850,639],[1050,635]],87:[[1000,623],[1075,615]]}
def project(i,P):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=np.asarray(P)-c;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1)
def line(i,x,bottom=False):
 slope,grade,H,offset,capShift=x;p=anchor+np.array([offset,capShift-(H if bottom else 0),0]);return project(i,np.array([p,p+np.array([-slope*20,-grade*20,-20])]))
def err(i,x,m,bottom=False):
 a,b=line(i,x,bottom);e=b-a;n=np.array([-e[1],e[0]])/np.linalg.norm(e);return (np.asarray(m)-a)@n
def objective(x):
 return np.concatenate([err(i,x,p)for i,p in top.items()]+[err(i,x,p,True)for i,p in base.items()]+[np.array([(x[2]-fit['heightM'])*5])])
x=least_squares(objective,[.8,0,1,-.35,-.02],bounds=([.2,-.06,.65,-.9,-.2],[2.5,.06,1.3,.9,.15]),loss='soft_l1',f_scale=2).x
p=anchor+np.array([x[3],x[4],0]);out={'limits':'Local conditional straight stone parapet line, anchored to approximate reconstructed 1.055m plinth. Annotation and calibration uncertainty; no claim exact join with previous segment. Reserve colors unused.','lineAnchorXYZ':p.tolist(),'slopeXperZ':float(x[0]),'gradeYperZ':float(x[1]),'heightM':float(x[2]),'trainTopMarks':top,'trainBottomMarks':base,'reserveTopMarks':reserve,'trainTopNormalResidualPx':{i:err(i,x,m).tolist()for i,m in top.items()},'trainBottomNormalResidualPx':{i:err(i,x,m,True).tolist()for i,m in base.items()},'reserveTopNormalResidualPx':{i:err(i,x,m).tolist()for i,m in reserve.items()}}
(D/'next-wall-fit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
for i in list(top)+list(reserve):
 im=Image.open(D/f'source{i}-parapet-private.jpg');dr=ImageDraw.Draw(im)
 for b,color in [(False,'cyan'),(True,'yellow')]:
  a,z=line(i,x,b);e=z-a;e/=np.linalg.norm(e);dr.line([tuple(a-e*1400),tuple(a+e*1400)],fill=color,width=2)
 im.crop((0,500,1100,800)).save(D/f'next-wall-fit-{i}-private.jpg')
