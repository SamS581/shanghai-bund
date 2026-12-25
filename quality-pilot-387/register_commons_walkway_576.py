"""Fit the historic CC0 walking-height image via explicit landmark tracks,
fixed known focal range and physically plausible camera attitude. GPS not used
because its coordinate differs by hundreds of metres from recognizable view.
Two distant skyline landmarks reserved, not used in pose fit."""
import json,math,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageOps,ImageDraw
p=Path('quality-pilot-387');q=p/'commons-day-568'
r=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'))
prev=json.load(open(p/'west-landmarks-483-fit.json'))
r['customsFlagpoleBase']=prev['customsFlagpoleBase']
obs={
 'bankChinaEastRoofSouthCorner':(866.5,239.5),
 'bankChinaEastRoofNorthCorner':(938.5,193.5),
 'peaceHotelLanternTop':(812.5,266.5),
 'customsNorthClockCenter':(430.5,457.5),
 'customsFlagpoleBase':(430.5,431.0),
 'pointedSouthTowerApex':(85,408),
 'bundCenterCrownTop':(544.5,394),
}
keys=list(obs);X=np.array([r[k]['worldM'] for k in keys]);uv=np.array([obs[k] for k in keys]);train=np.arange(5);test=np.arange(5,7)
# Resized view at 1200 x 800. Known 24mm full-frame, modest margin for source crop.
W,H=1200,800
lo=[-40,-3,-470,85,5,-4,760];hi=[45,3,-195,130,17,4,850]
def pose(theta):
 x,y,z,yaw,pitch,roll,f=theta;ya,pi,ro=np.deg2rad([yaw,pitch,roll])
 fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)])
 rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr)
 R=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);return np.array([x,y,z]),R,f
def project(theta,ids):
 C,R,f=pose(theta);Y=(X[ids]-C)@R.T;xy=Y[:,:2]/np.maximum(Y[:,2:],.1)*f+[W/2,H/2]
 return xy
def fun(theta):
 xy=project(theta,train)
 return ((xy-uv[train])/np.array([1.0,1.0,1.0,1.8,1.8])[:,None]).ravel()
fits=[least_squares(fun,[x,-.3,z,yaw,11,0,800],bounds=(lo,hi),loss='soft_l1',f_scale=3,max_nfev=400) for x in [0,15] for z in [-250,-300,-365] for yaw in [100,113]]
fit=min(fits,key=lambda a:a.cost);T=fit.x;C,R,f=pose(T);xy=project(T,np.arange(len(keys)));errors=np.linalg.norm(xy-uv,axis=1)
report={'source':'20191112 Bund walkway-1.jpg; Balon Greyjoy CC0','cameraWorldM':C.tolist(),'R':R.tolist(),'K':[[f,0,W/2],[0,f,H/2],[0,0,1]],'size':[W,H],'attitudeDeg':T[3:6].tolist(),'focalPx':float(f),'objective':float(fit.cost),'trainingMedianPx':float(np.median(errors[train])),'trainingMaxPx':float(np.max(errors[train])),'reservedMedianPx':float(np.median(errors[test])),'points':[{'name':k,'worldM':o.tolist(),'sourcePx':u.tolist(),'projectedPx':x.tolist(),'errorPx':float(e),'role':'train' if i<5 else 'reserve'} for i,(k,o,u,x,e) in enumerate(zip(keys,X,uv,xy,errors))],'bounds':{'lower':lo,'upper':hi},'limits':'Static landmarks triangulated in native training sources; far features less accurate and reserved independently. Photo itself from outside reconstructed north endpoint if z<-201. GPS EXIF conflicts with visual geography; no production transfer or walking corridor claim.'}
report['accepted']=bool(report['trainingMedianPx']<4 and report['trainingMaxPx']<10 and report['reservedMedianPx']<24 and abs(T[6]-760)>1 and abs(T[6]-850)>1)
(q/'walkway-2019-1-calibration-576-private.json').write_text(json.dumps(report,indent=2))
im=ImageOps.exif_transpose(Image.open(q/'walkway-2019-1.jpg')).resize((W,H));d=ImageDraw.Draw(im)
for i,(k,u,x,e) in enumerate(zip(keys,uv,xy,errors)):
 d.ellipse((u[0]-4,u[1]-4,u[0]+4,u[1]+4),outline='#ffff00',width=2);d.ellipse((x[0]-4,x[1]-4,x[0]+4,x[1]+4),outline='#00ff00' if i<5 else '#ff00ff',width=2);d.line((u[0],u[1],x[0],x[1]),fill='white',width=1);d.text((u[0]+7,u[1]+7),f'{k}: {e:.1f}px',fill='white',stroke_width=1,stroke_fill='black')
im.save(q/'walkway-2019-1-calibration-576-overlay-private.jpg',quality=94)
print(json.dumps({k:v for k,v in report.items() if k!='points'},indent=2))
print([(x['name'],round(x['errorPx'],2)) for x in report['points']])
