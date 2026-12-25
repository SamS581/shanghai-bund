"""Register untouched CC0 2025 oblique photo using separately measured
window axes and distant landmarks, with star/finial coordinates reserved.
This is a street-level evaluation camera, not a claimed walkable point."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'hsbc-native-day-838';r=json.load(open(p/'hsbc-front-646/facade-window-fit-655-private.json'));q=json.load(open(p/'west-landmarks-483-fit.json'));g=json.load(open(p/'hsbc-dome-619/finial-fit-633-private.json'))
X=np.array(r['worldM']+[q['customsFrontClockCenter']['worldM'],q['hsbcLanternBase']['worldM'],[g['centerXZ'][0],g['starCenterY'],g['centerXZ'][1]],[g['centerXZ'][0],g['pedestalTopY'],g['centerXZ'][1]]])
U=np.array([[799,512],[799,602],[1101,637],[1102,686],[1234,393],[798,201],[795,100],[795,140]])
# Source EXIF Canon M2 18 mm with ~22.3mm sensor, f~1211 px at 1500px.
# Use bounded focal, roll and principal point rather than assume exact crop.
def pred(a):
 C=np.array(a[:3]);yaw,pitch,roll=np.deg2rad(a[3:6]);fw=np.array([np.cos(yaw)*np.cos(pitch),np.sin(pitch),np.sin(yaw)*np.cos(pitch)]);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(fw,right);R=np.stack([right*np.cos(roll)+down*np.sin(roll),-right*np.sin(roll)+down*np.cos(roll),fw]);V=(X-C)@R.T;u=V[:,:2]/np.maximum(V[:,2:],.1)*a[6]+[750,500];return C,R,u
bounds=([-65,-7,160,180,-12,-10,1070],[70,8,350,280,45,10,1380])
def err(a):return np.r_[(pred(a)[2][:6]-U[:6]).ravel(),.012*(a[6]-1211)]
sol=[]
for x in [-25,0,25]:
 for z in [200,240,285]:
  for yaw in [205,235,260]:sol.append(least_squares(err,[x,-3,z,yaw,15,0,1211],bounds=bounds,loss='soft_l1',f_scale=5,max_nfev=500))
a=min(sol,key=lambda x:x.cost).x;C,R,V=pred(a);errors=np.linalg.norm(V-U,axis=1)
rep={'source':'Suicasmo, HSBC Building, Shanghai 20250501-3.jpg, CC0','worldCameraM':C.tolist(),'worldToCamera':R.tolist(),'K':[[float(a[6]),0,750],[0,float(a[6]),500],[0,0,1]],'dimensions':[1500,1000],'trainingMedianPx':float(np.median(errors[:6])),'reservedMedianPx':float(np.median(errors[6:])),'role':'untouched colors: whole-image render evaluation only','fieldOfViewHorzDeg':float(np.rad2deg(2*np.arctan(750/a[6]))),'trainingControls':6,'reservedControls':2,'errorsPx':errors.tolist(),'accepted':bool(np.median(errors[:6])<8 and np.median(errors[6:])<18),'limitations':'Estimated principal point, focal bounded from EXIF; only six controls for pose; street-level view not in primary walking corridor; image taken during 2025.'}
(d/'oblique-844-calibration.json').write_text(json.dumps(rep,indent=2));print(rep)
im=Image.open(d/'HSBC Building, Shanghai 20250501-3.jpg').convert('RGB').resize((1500,1000));dr=ImageDraw.Draw(im)
for i,(u,v) in enumerate(zip(U,V)):
 dr.ellipse((u[0]-4,u[1]-4,u[0]+4,u[1]+4),outline='white',width=2);dr.ellipse((v[0]-5,v[1]-5,v[0]+5,v[1]+5),outline=('lime' if i<6 else 'magenta'),width=2);dr.line((*u,*v),fill='white',width=2)
im.save(d/'oblique-844-calibration-overlay.jpg',quality=92)
