"""Fit November 2026 as-built construction envelope (not finished 480 m
design) using actual seven calibrated promenade sources plus weak street
position. Official Hongkou Lot 91 boundaries and OSM construction polygon
anchor site. Five source photos fit, two separated source checks held out.
"""
from pathlib import Path
import json,numpy as np,cv2
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');Q=json.load(open(p/'views-private.json'))
# Native crop manual scanline estimates (left,right,y) for dark upper-jacket
# top, wider protection band top, band lower edge. Crane excluded.
O=np.array([[[367,422,350],[361,428,440],[359,430,475]],[[365,417,350],[356,425,437],[355,428,473]],[[369,420,350],[360,428,437],[359,429,469]],[[370,417,347],[368,428,430],[366,430,468]],[[368,419,348],[359,425,425],[358,430,464]],[[383,440,344],[380,445,425],[379,446,460]],[[395,443,338],[390,449,417],[391,450,457]]],float)
# First five for fit, latter two excluded; dimensions are not measured survey.
fit_idx=np.arange(5);test_idx=np.arange(5,7);theta=np.linspace(0,2*np.pi,64,endpoint=False)
def poly(a,l):
 x,z=a[:2];ang=a[2];Y=a[3:6][l];R=a[6:9][l];# rounded octagonal cross section, interpolated vertex ring
 th=theta+ang;return np.stack([x+R*np.cos(th),np.full(64,Y),z+R*np.sin(th)],1)
def project(P,q):
 r=(P-np.array(q['C']))@np.array(q['R']).T;H,W=q['shape'];return r[:,:2]/r[:,2,None]*q['F']+[W/2,H/2]
def predict(a):
 out=[]
 for q in Q:
  v=[]
  for l in range(3):
   uv=project(poly(a,l),q);lo=uv[:,0].min();hi=uv[:,0].max();v.append([lo,hi,np.median(uv[:,1])])
  out.append(v)
 return np.array(out)
def fun(a):
 pred=predict(a);return np.r_[(pred[fit_idx]-O[fit_idx]).ravel(),(a[0]-1147)/15,(a[1]+1672)/15, max(0,a[4]-a[3]+5)*3,max(0,a[5]-a[4]+5)*3]
initial=[1147,-1672,0,245,145,108,30,39,40];lo=[1070,-1740,-1,180,90,50,10,15,15];hi=[1225,-1600,1,320,210,160,65,70,70];fit=least_squares(fun,initial,bounds=(lo,hi),loss='soft_l1',f_scale=3,max_nfev=1500);a=fit.x;pred=predict(a);error=np.abs(pred-O);rows=[{'case':q['name'],'role':'fit' if i<5 else 'check','medianAbsPx':float(np.median(error[i])),'maxAbsPx':float(error[i].max())} for i,q in enumerate(Q)]
# Additional upper frame height estimated from actual source top of core;
# fixed roof centroid xz and source projection invert y. No cranes.
coreY=[]
for i in fit_idx:
 q=Q[i];C=np.array(q['C']);R=np.array(q['R']);F=q['F'];# horizontal projection near actual top at 1024 crop
 px=np.array([400,315]);ray=np.array([(px[0]-400)/F,(px[1]-300)/F,1.])@R
 depth=((a[0]-C[0])*ray[0]+(a[1]-C[2])*ray[2])/(ray[0]**2+ray[2]**2);coreY.append(float(C[1]+ray[1]*depth))
res={'source':'OSM construction way 442978942 (ODbL 1.0); Hongkou District official Lot 91 project https://www.shhk.gov.cn/English/006002/006002001/20251229/196cb8dd-6cb2-49ec-a1e2-f11de299d414.html; 2026 Mapillary street photos and calibrated promenade source photos CC BY-SA 4.0.','centerXZ':a[:2].tolist(),'upperJacketY':float(a[3]),'wideBandTopY':float(a[4]),'wideBandBottomY':float(a[5]),'profileRadiiM':a[6:9].tolist(),'estimatedCoreTopY':float(np.median(coreY)),'fitMedianPx':float(np.median(error[fit_idx])),'checkMedianPx':float(np.median(error[test_idx])),'checkMaxPx':float(error[test_idx].max()),'views':rows,'limits':'Approximate circular/rounded envelope of observed construction stage; manual scanline estimates, no final 480 m tower, cranes omitted. Two separated training camera checks and actual whole-photo reserve evaluation still needed.'}
(p/'profile-1228-public.json').write_text(json.dumps(res,indent=2));(p/'profile-1228-private.json').write_text(json.dumps({'params':a.tolist(),'obs':O.tolist(),'pred':pred.tolist()},indent=2));print(res,flush=True)
grid=Image.new('RGB',(800*2,620*4),'#222');dr=ImageDraw.Draw(grid)
for j,q in enumerate(Q):
 im=Image.open(p/(q['name']+'-private.png'));g=ImageDraw.Draw(im)
 for l in range(3):
  x0,x1,y=O[j,l];a0,a1,ay=pred[j,l];g.line([(x0,y),(x1,y)],fill='white',width=2);g.line([(a0,ay),(a1,ay)],fill='lime',width=2)
 x=j%2*800;y=j//2*620;grid.paste(im,(x,y));dr.text((x+3,y+602),q['name']+(' check' if j>=5 else ' fit')+' | white observed, green fitted',fill='white')
grid.save(p/'profile-1228-proof-private.jpg',quality=93)
