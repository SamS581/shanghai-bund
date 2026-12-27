"""Fit the actual continuous parapet between the two separately triangulated lamp plinths."""
from pathlib import Path
from scipy.optimize import least_squares
import numpy as np,json
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-parapet-views-1769';O=J/'signal-middle-parapet-1780';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(D/'parapet-camera-public.json'))['views']};old=json.load(open(J/'signal-south-stone-parapet-1767/plinth-step-public.json'));new=json.load(open(J/'signal-south-parapet-next-1773/next-plinth-fit-public.json'));P0=np.array(old['features']['right_wall_step_cap']['worldXYZ']);P1=np.array(new['features']['frontRightCap']['worldXYZ'])
# Front coping edge and actual lower seam over the continuous middle span, avoiding occluding figures.
top={75:[[100,597],[250,605],[450,617],[650,630],[800,638]],76:[[100,613],[200,617],[400,627],[600,638],[800,648],[1000,659]],77:[[100,631],[300,635],[500,641],[700,646],[900,652],[1050,658]]}
base={75:[[100,643],[250,650],[450,670],[650,687],[800,703]],76:[[100,665],[200,669],[400,681],[600,694],[800,708],[1000,724]],77:[[100,680],[300,690],[500,696],[700,705],[900,714],[1050,718]]}
# Reserve annotation after fixing training-mark fit; all reserve colors excluded from construction.
def project(i,P):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=np.asarray(P)-c;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1)
def point(x,z,b=False):return np.array([x[0]+x[1]*(z-P0[2]),x[2]+x[3]*(z-P0[2])-(x[4] if b else 0),z])
def line(i,x,b=False):return project(i,np.stack([point(x,P0[2],b),point(x,P1[2],b)]))
def err(i,x,m,b=False):
 a,b=line(i,x,b);e=b-a;n=np.array([-e[1],e[0]])/np.linalg.norm(e);return (np.asarray(m)-a)@n
def objective(x):
 a,b=point(x,P0[2]),point(x,P1[2]);return np.concatenate([err(i,x,m)for i,m in top.items()]+[err(i,x,m,True)for i,m in base.items()]+[np.array([(a[0]-P0[0])*4,(b[0]-P1[0])*4,(a[1]-P0[1])*4,(b[1]-P1[1])*4])])
x=least_squares(objective,[P0[0],(P1[0]-P0[0])/(P1[2]-P0[2]),P0[1],(P1[1]-P0[1])/(P1[2]-P0[2]),.95],bounds=([P0[0]-1,.5,P0[1]-.4,-.06,.65],[P0[0]+1,1.2,P0[1]+.4,.06,1.3]),loss='soft_l1',f_scale=2).x
out={'limits':'Conditional straight middle wall fit to three source views and two earlier plinth anchor priors. Endpoints must still accommodate plinth cap projections; reserve views not used to optimize. No wall geometry selected.','trainRows':list(top),'reserveRows':[78,79,80],'topMarks':top,'baseMarks':base,'firstAnchor':P0.tolist(),'secondAnchor':P1.tolist(),'fittedFirstTop':point(x,P0[2]).tolist(),'fittedSecondTop':point(x,P1[2]).tolist(),'slopeXperZ':float(x[1]),'gradeYperZ':float(x[3]),'heightM':float(x[4]),'trainNormalResidualPx':{i:{'top':err(i,x,top[i]).tolist(),'base':err(i,x,base[i],True).tolist()}for i in top}}
(O/'middle-wall-fit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
for i in list(top)+[78,79,80]:
 im=Image.open(D/f'source{i}-parapet-private.jpg');dr=ImageDraw.Draw(im)
 for b,color in [(False,'cyan'),(True,'yellow')]:
  a,z=line(i,x,b);e=z-a;e/=np.linalg.norm(e);dr.line([tuple(a-e*1400),tuple(a+e*1400)],fill=color,width=2)
 im.crop((0,500,1100,800)).save(O/f'middle-wall-fit-{i}-private.jpg')
