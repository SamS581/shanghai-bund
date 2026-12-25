"""Refit the licensed 2025 oblique night landmark photo against actual measured
upright Customs tower corners, flag axis and clock centers. Reserve several
distinct landmarks; no night image treated as independent validation of geometry."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'commons-walk-572';r=p/'customs-south-clock-592';F=json.load(open(r/'flagpole-fit-625-private.json'));A=json.load(open(r/'tower-shell-fit-611-private.json'))['fit'];B=json.load(open(r/'lower-shaft-fit-612-private.json'));S=json.load(open(r/'south-clock-fit-private.json'))['worldM'];E=json.load(open(p/'west-clock-483-face-report.json'))['frontClockCenterM'];old=json.load(open(d/'night-bund-2025-west-calibration-582-constrained-private.json'))
data={
'flagTop':([F['axisXZ'][0],F['topY'],F['axisXZ'][1]],[214.5,189.5]),
'flagBase':([F['axisXZ'][0],F['baseY'],F['axisXZ'][1]],[215,244.0]),
'southClock':(S,[209.0,312.0]),'eastClock':(E,[236.0,312.0]),
'SW-upper':(A['cornerXYZ']['SW-upper'],[190.0,295.0]),'SE-upper':(A['cornerXYZ']['SE-upper'],[226.0,294.0]),'NE-upper':(A['cornerXYZ']['NE-upper'],[244.2,297.0]),
'SE-lower':(A['cornerXYZ']['SE-lower'],[225.8,330.0]),'NE-lower':(A['cornerXYZ']['NE-lower'],[244.2,332.5]),
'S W shaft top':(B['cornerXYZ']['SW-top'],[184.0,345.0]),'SE shaft top':(B['cornerXYZ']['SE-top'],[227.5,348.0]),'NE shaft top':(B['cornerXYZ']['NE-top'],[251.5,350.0]),
'SE shaft bottom':(B['cornerXYZ']['SE-bottom'],[228.4,374.0]),'NE shaft bottom':(B['cornerXYZ']['NE-bottom'],[251.1,377.0])}
keys=list(data);X=np.array([v[0] for v in data.values()]);U=np.array([v[1] for v in data.values()]);tr=np.array([0,1,2,3,4,5,6,7,10,11]);te=np.array([i for i in range(len(keys)) if i not in tr])
x0=np.r_[old['cameraWorldM'],old['attitudeDeg'],old['focalPx']];lo=x0-np.array([80.,14.,110.,8.,5.,4.,220.]);hi=x0+np.array([80.,14.,110.,8.,5.,4.,220.])
def proj(a):
 C=a[:3];ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);P=(X-C)@R.T;uv=P[:,:2]/P[:,2:]*a[6]+[600,400];return C,R,uv
def err(a):
 d=(proj(a)[2][tr]-U[tr]).ravel();reg=(a-x0)/np.array([80.,8.,80.,6.,4.,3.,130.]);return np.r_[d,reg]
sol=least_squares(err,x0,bounds=(lo,hi),loss='soft_l1',f_scale=2.5,max_nfev=700);a=sol.x;C,R,uv=proj(a);e=np.linalg.norm(uv-U,axis=1);base=np.linalg.norm(proj(x0)[2]-U,axis=1)
res={'source':old['source'],'cameraWorldM':C.tolist(),'R':R.tolist(),'K':[[float(a[6]),0,600],[0,float(a[6]),400],[0,0,1]],'size':[1200,800],'attitudeDeg':a[3:6].tolist(),'focalPx':float(a[6]),'trainingMedianPx':float(np.median(e[tr])),'reservedMedianPx':float(np.median(e[te])),'oldReservedMedianPx':float(np.median(base[te])),'oldTrainingMedianPx':float(np.median(base[tr])),'points':[dict(name=k,observation=u.tolist(),projected=v.tolist(),errorPx=float(q),role='train' if i in tr else 'reserved') for i,(k,u,v,q) in enumerate(zip(keys,U,uv,e))],'limits':'Single approximate night-photo pose refined using measured tower components; bloom and approximate shell boundaries. Some reserved corners may be uncertain; not actual scan or whole-photo holdout.'}
(d/'customs-night-registration-658-private.json').write_text(json.dumps(res,indent=2));print(res)
im=Image.open(d/'night-bund-2025.jpg').convert('RGB').resize((1200,800));crop=(165,180,270,385);im=im.crop(crop).resize((420,820));dr=ImageDraw.Draw(im)
for i,(u,v) in enumerate(zip(U,uv)):
 u=(u-np.array(crop[:2]))*4;v=(v-np.array(crop[:2]))*4;dr.ellipse((u[0]-4,u[1]-4,u[0]+4,u[1]+4),outline='white',width=1);dr.ellipse((v[0]-4,v[1]-4,v[0]+4,v[1]+4),outline='lime' if i in tr else 'magenta',width=2);dr.line((*u,*v),fill='white',width=1)
im.save(d/'customs-night-registration-658-overlay-private.jpg',quality=93)
