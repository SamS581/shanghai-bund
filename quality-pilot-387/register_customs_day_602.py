"""Register licensed 2024 portrait daytime source using independently
triangulated landmark geometry and approximate native EXIF equivalent focal.
Reserve three clock-housing landmarks for error assessment. Do not select
projection solely on this small, uncertain landmark fit."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
p=Path('quality-pilot-387');q=p/'commons-day-568';D=json.load(open(p/'west-landmarks-483-fit.json'));D.update(json.load(open(p/'customs-north-clock-598/housing-fit-601-private.json')));D['customsNorthClockCenter']=json.load(open(p/'customs-north-clock-598/north-clock-fit-private.json'))
# Manual positions in normalized 600x800 portrait. Focal EXIF 61mm equivalent.
obs={'customsFrontClockCenter':(316.3,367.5),'customsNorthClockCenter':(362.4,363.5),'customsFlagpoleBase':(342.5,263.0),'hsbcLanternBase':(138.3,529.0),'NE-upper':(340.6,332.4),'NE-lower':(340.9,397.1),'ESE-upper':(301.9,346.6),'NWN-upper':(386.0,339.0)}
keys=list(obs);X=np.array([D[k]['worldM'] for k in keys]);U=np.array(list(obs.values()));tr=np.arange(5);te=np.arange(5,8)
# Position unconstrained in local world except expected geometry; no fake GPS.
lo=[-40,-6,-130,85,0,-8,1170];hi=[90,8,85,185,35,8,1650]
def model(a):
 C=np.array(a[:3]);ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);v=(X-C)@R.T;return C,R,v[:,:2]/np.maximum(v[:,2:],.1)*a[6]+[300,400]
def err(a):
 w=np.array([1.,1.5,1.,1.3,1.6]);return np.r_[((model(a)[2][tr]-U[tr])/w[:,None]).ravel(),(a[6]-1410)/80]
fits=[least_squares(err,[x,1,z,ya,18,0,1410],bounds=(lo,hi),loss='soft_l1',f_scale=4,max_nfev=350) for x in [-10,20,65] for z in [-55,-15,35] for ya in [115,145,165]]
a=min(fits,key=lambda a:a.cost).x;C,R,uv=model(a);e=np.linalg.norm(uv-U,axis=1)
rep={'source':'Nikolamikovic82, The Bund Shanghai 2; CC0','cameraWorldM':C.tolist(),'R':R.tolist(),'K':[[float(a[6]),0,300],[0,float(a[6]),400],[0,0,1]],'size':[600,800],'focalPx':float(a[6]),'attitudeDeg':a[3:6].tolist(),'trainingMedianPx':float(np.median(e[tr])),'reservedMedianPx':float(np.median(e[te])),'points':[dict(key=k,sourcePx=u.tolist(),projectedPx=v.tolist(),errorPx=float(w),role='train' if i<5 else 'reserve') for i,(k,u,v,w) in enumerate(zip(keys,U,uv,e))],'limits':'Small geometry landmark fit, no absolute GPS claim; source perspective and upper housing estimates uncertain. Reserve landmarks are separate observations in same photograph, not held-out photos.'}
rep['candidate']=bool(rep['trainingMedianPx']<7 and rep['reservedMedianPx']<12)
(q/'customs-2024-2-calibration-602-private.json').write_text(json.dumps(rep,indent=2))
im=ImageOps.exif_transpose(Image.open(q/'customs-2024-2.jpg')).convert('RGB').resize((600,800));d=ImageDraw.Draw(im)
for i,(k,u,v,w) in enumerate(zip(keys,U,uv,e)):
 d.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white',width=1);d.ellipse((v[0]-3,v[1]-3,v[0]+3,v[1]+3),outline='green' if i<5 else 'magenta',width=2);d.line((*u,*v),fill='white');d.text((u[0]+5,u[1]+3),f'{k} {w:.1f}',fill='white',stroke_width=1,stroke_fill='black')
im.save(q/'customs-2024-2-calibration-602-overlay-private.jpg',quality=94)
print(json.dumps({k:v for k,v in rep.items() if k!='points'},indent=2));print([(k,round(w,2)) for k,w in zip(keys,e)])
