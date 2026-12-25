"""Fit two front native day photo cameras against independently measured
facade window axes, finial and lantern anchors; no oblique holdout colors.
Local observed drum corner quads will be used where the global projection
is imperfect. Results are estimated poses, not exact surveyed cameras."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'hsbc-native-day-838'
r=json.load(open(p/'hsbc-front-646/facade-window-fit-655-private.json'));q=json.load(open(p/'west-landmarks-483-fit.json'));g=json.load(open(p/'hsbc-dome-619/finial-fit-633-private.json'));dr=json.load(open(p/'hsbc-dome-619/drum-corner-fit-640-private.json'))
print('lanternBase',q['hsbcLanternBase']['worldM'])
# Four front facade window axes are the same as 838. Additional independent
# world anchors measured in the route capture: star, pedestal top/base,
# lantern base. The star and pedestal must not define local drum texture.
X=np.array(r['worldM']+[[g['centerXZ'][0],g[k],g['centerXZ'][1]] for k in ['starCenterY','pedestalTopY','pedestalBottomY']]+[q['hsbcLanternBase']['worldM']])
spec=[('2025','HSBC Building, Shanghai 20250501-1.jpg',1000,1211,[[448,529],[442,610],[1017,503],[1022,585],[779,37],[779,85],[779,116],[779,140]]),('2021','上海外滩汇丰银行大楼2021.jpg',958,674,[[581,524],[581,574],[917,524],[918,573],[749,177],[749,218],[749,245],[749,266]])]
results={}
for name,fn,H,f0,U in spec:
 U=np.array(U,dtype=float);center=np.array([750,H/2])
 def pred(a,XYZ=X):
  C=np.array(a[:3]);yaw,pitch,roll=np.deg2rad(a[3:6]);fw=np.array([np.cos(yaw)*np.cos(pitch),np.sin(pitch),np.sin(yaw)*np.cos(pitch)]);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(fw,right);R=np.stack([right*np.cos(roll)+down*np.sin(roll),-right*np.sin(roll)+down*np.cos(roll),fw]);V=(np.asarray(XYZ)-C)@R.T;u=V[:,:2]/np.maximum(V[:,2:],.1)*a[6]+center;return C,R,u
 # First four axes and two upper anchors for pose; reserve two other anchors.
 fit=[0,1,2,3,4,7];reserved=[5,6]
 def err(a):return np.r_[(pred(a)[2][fit]-U[fit]).ravel(),.015*(a[6]-f0)]
 bounds=([-35,-9,110,140,-15,-18,f0*.7],[140,14,240,220,50,18,f0*1.9])
 sol=[]
 for x in [-10,20,50,80]:
  for z in [155,183,210]:
   sol.append(least_squares(err,[x,-2,z,180,14,0,f0],bounds=bounds,loss='soft_l1',f_scale=4,max_nfev=600))
 a=min(sol,key=lambda v:v.cost).x;C,R,V=pred(a);e=np.linalg.norm(V-U,axis=1)
 tt=pred(a,dr['topCornersWorldM'])[2];bb=pred(a,dr['bottomCornersWorldM'])[2]
 res={'name':name,'source':fn,'worldCameraM':C.tolist(),'worldToCamera':R.tolist(),'K':[[float(a[6]),0,750],[0,float(a[6]),H/2],[0,0,1]],'dimensions':[1500,H],'trainingMedianPx':float(np.median(e[fit])),'reservedMedianPx':float(np.median(e[reserved])),'errorsPx':e.tolist(),'projectedDrumTopCornersPx':tt.tolist(),'projectedDrumBottomCornersPx':bb.tolist(),'limits':'Approximate pinhole pose with focal prior; source may be perspective-corrected, local material quads explicitly aligned to visible corners.'};results[name]=res;print(name,res)
 im=Image.open(d/fn).convert('RGB').resize((1500,H));draw=ImageDraw.Draw(im)
 for i,(u,v) in enumerate(zip(U,V)):
  draw.ellipse((u[0]-4,u[1]-4,u[0]+4,u[1]+4),outline='white',width=2);draw.ellipse((v[0]-5,v[1]-5,v[0]+5,v[1]+5),outline='lime' if i in fit else 'magenta',width=2)
 for i,(u,v) in enumerate(zip(tt,bb)):
  draw.line([tuple(u),tuple(v)],fill='yellow',width=2);draw.text(tuple(u),str(i),fill='yellow',stroke_width=1,stroke_fill='black')
 im.save(d/f'drum-{name}-projected.jpg',quality=92)
(d/'drum-849-source-poses.json').write_text(json.dumps(results,indent=2))
