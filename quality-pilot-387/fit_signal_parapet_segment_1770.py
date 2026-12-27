"""Fit local wall continuation using same measured plinth step corner and matching adjacent edge.
This corrects failed unconstrained global line by keeping a physical anchor and positive height.
"""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-stone-parapet-1767';C=J/'signal-south-parapet-views-1769';a=json.load(open(C/'parapet-camera-public.json'));cams={q['row']:q for q in a['views']};fit=json.load(open(D/'plinth-step-public.json'));step=np.array(fit['features']['right_wall_step_cap']['worldXYZ'])
# Main wall same adjacent top/front cap edge immediately right of the *same* plinth.
top={71:[[450,580],[650,604],[850,626],[1030,647]],73:[[550,618],[800,642],[1050,666]],74:[[670,640],[850,654],[1050,669]]}
base={71:[[450,623],[650,648],[850,671],[1030,692]],73:[[550,674],[800,698],[1050,722]],74:[[670,707],[850,722],[1050,738]]}
res={72:[[500,602],[650,620],[850,639],[1030,659]]}
def project(i,p):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=np.asarray(p)-c;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1)
def line(i,x,bottom=False):
 # Direction towards lower z/right in image. Parameterization z-offset; not per-camera line.
 slope,grade,H=x;P=step.copy();P[1]-=H if bottom else 0
 V=np.array([P,P+np.array([-slope*28,-grade*28,-28])]);p0,p1=project(i,V);return p0,p1
def err(i,x,marks,bottom=False):
 a,b=line(i,x,bottom);e=b-a;n=np.array([-e[1],e[0]])/np.linalg.norm(e);return(np.asarray(marks)-a)@n
def errall(x):return np.concatenate([err(i,x,p)for i,p in top.items()]+[err(i,x,p,True)for i,p in base.items()]+[np.array([(x[2]-fit['rightHeightM'])*5])])
x=least_squares(errall,[.85,0.,.95],bounds=([.2,-.06,.65],[2.5,.06,1.25]),loss='soft_l1',f_scale=2.0).x
out={'limits':'Conditional 3D straight continuation of one local stone parapet segment, anchored by independently triangulated plinth corner. Approximate measured top and base edge marks. Extent not yet established. Existing guard geometry must be audited before any change.','anchorXYZ':step.tolist(),'slopeXperZ':float(x[0]),'gradeYperZ':float(x[1]),'heightM':float(x[2]),'trainTopMarks':top,'trainBottomMarks':base,'reserveTopMarks':res,'trainTopNormalResidualPx':{i:err(i,x,p).tolist()for i,p in top.items()},'trainBaseNormalResidualPx':{i:err(i,x,p,True).tolist()for i,p in base.items()},'reserveTopNormalResidualPx':{i:err(i,x,p).tolist()for i,p in res.items()}}
(D/'parapet-segment-fit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
for i in list(top)+list(res):
 im=Image.open(C/f'source{i}-parapet-private.jpg');dr=ImageDraw.Draw(im)
 for b,color in [(False,'cyan'),(True,'yellow')]:
  a1,b1=line(i,x,b);e=b1-a1;e=e/np.linalg.norm(e);dr.line([tuple(a1),tuple(a1+e*1600)],fill=color,width=2)
 im.crop((0,500,1100,800)).save(D/f'segment-fit-{i}-private.jpg')
