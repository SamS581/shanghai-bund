"""Estimate existing west promenade solid cap line from native training image edges.
No scene editing and no whole-photo reserve used to fit.
"""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');C=J/'signal-south-roadside-wide-1762';O=J/'signal-south-stone-parapet-1767';O.mkdir(exist_ok=True)
a=json.load(open(C/'foliage-camera-public.json'));cams={q['row']:q for q in a['views']}
def project(i,p):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=np.asarray(p)-c;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1)
# Front lip of the pale cap, not rear lip or lamp plinth. Different views see a long straight local segment.
top={73:[[550,615],[780,637],[1030,660]],77:[[350,633],[650,642],[1010,650]],81:[[650,631],[830,611],[1050,590]]}
bottom={73:[[550,680],[780,699],[1020,720]],77:[[350,685],[650,696],[1010,712]],81:[[675,690],[830,671],[1050,650]]}
reserveTop={69:[[380,550],[610,602],[840,655]],70:[[380,568],[600,606],[840,647]]}
def line(i,fit):
 x,b,h=fit;z=np.array([565.,625.]);q=project(i,np.stack([x+b*(z-590),np.full(2,h),z],-1));return q
def residual(i,fit,obs):
 a,b=line(i,fit);e=b-a;n=np.array([-e[1],e[0]])/np.linalg.norm(e);return (np.array(obs)-a)@n
x=least_squares(lambda q:np.concatenate([residual(i,q,mark)for i,mark in top.items()]),[225,.8,.8],loss='soft_l1',f_scale=2).x
# base line constrained parallel, allow a small physical face offset in x and variable height.
base=least_squares(lambda q:np.concatenate([residual(i,[q[0],x[1],q[1]],mark)for i,mark in bottom.items()]),[x[0],x[2]-.85],loss='soft_l1',f_scale=2).x
# Constrain physically consistent vertical face before any selection; raw unconstrained is reported above.
# The actual photographed cap-to-base height is about 0.8-1.1m by visual human-scale estimate, not a survey.
# Fit edge orientation, offset and positive height jointly, keep top and base xz aligned.
def joint(q):
 xx,b,h,H=q
 return np.concatenate([residual(i,[xx,b,h],mark) for i,mark in top.items()]+[residual(i,[xx,b,h-H],mark) for i,mark in bottom.items()]+[np.asarray([(H-.92)*3])])
jfit=least_squares(joint,[229,.9,-.4,.9],bounds=([215,.45,-4,.6],[245,1.2,4,1.35]),loss='soft_l1',f_scale=3).x
print('joint physically constrained',jfit, 'top residuals', {i:np.round(residual(i,jfit[:3],p),2).tolist()for i,p in top.items()},'bottom', {i:np.round(residual(i,[jfit[0],jfit[1],jfit[2]-jfit[3]],p),2).tolist()for i,p in bottom.items()})
out={'jointConstrainedFit':jfit.tolist(),'jointTrainingPx':joint(jfit).tolist(),'jointReserveTopPx':{i:residual(i,jfit[:3],p).tolist()for i,p in reserveTop.items()},'limits':'Conditional local straight cap and front base inferred from manually marked projected top and bottom edges, assumed horizontal and same wall section. Source whole-photo reserves separate. Exact extent/step transitions and scene collision still require audit.','trainRows':list(top),'topMarks':top,'bottomMarks':bottom,'reserveTopMarks':reserveTop,'topFitXatZ590_slope_Y':x.tolist(),'baseFitXatZ590_Y':base.tolist(),'heightM':float(x[2]-base[1]),'topTrainingNormalResidualPx':{i:residual(i,x,p).tolist()for i,p in top.items()},'bottomTrainingNormalResidualPx':{i:residual(i,[base[0],x[1],base[1]],p).tolist()for i,p in bottom.items()},'reserveTopNormalResidualPx':{i:residual(i,x,p).tolist()for i,p in reserveTop.items()}}
(O/'parapet-fit-constrained-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
# plot training and reserved line overlay.
from PIL import Image,ImageDraw
for i in list(top)+list(reserveTop):
 im=Image.open(C/f'source{i}-foliage-private.jpg');d=ImageDraw.Draw(im)
 for q,col in [(x,'cyan'),([base[0],x[1],base[1]],'yellow')]:
  a,b=line(i,q);e=b-a;e=e/np.linalg.norm(e);d.line([tuple(a-e*2500),tuple(a+e*2500)],fill=col,width=2)
 im.save(O/f'wall-fit-constrained-{i}-private.jpg')
