"""Geometrically register licensed Balon Greyjoy 2019 street-side daytime
photo, using actual north landmarks and independently measured South clock.
Photo exposure and old street-side landscaping differ from current capture.
Do not infer that its GPS proves an upper walkable location."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
p=Path('quality-pilot-387');out=p/'commons-walk-572'
D=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'));D.update(json.load(open(p/'west-landmarks-483-fit.json')));D['customsSouthClockCenter']=json.load(open(p/'customs-south-clock-592/south-clock-fit-private.json'))
obs={
 'customsSouthClockCenter':(316,192),
 'customsFrontClockCenter':(350.5,197.5),
 'customsFlagpoleBase':(329,117.5),
 'hsbcLanternBase':(18.5,91.5),
 'peaceHotelLanternTop':(663,353),
 'peaceLanternBaseRoofPeak':(663,366),
 'peaceEastRoofSouthCorner':(663,396),
 'peaceEastRoofNorthCorner':(679,399),
 'bankChinaEastRoofSouthCorner':(704,378),
 'bankChinaEastRoofNorthCorner':(725,382)
}
keys=list(obs);X=np.array([D[k]['worldM'] for k in keys]);U=np.array(list(obs.values()));tr=np.arange(6);te=np.arange(6,10)
# Camera is Canon EOS 5D Mark III full-frame 28mm lens, published photo
# cropped to 4633 width; exact crop unknown, use bounded focal range.
lo=[-75,-5,155,205,-2,-5,900];hi=[95,6,355,282,22,5,1300]
def model(a):
 C=np.array(a[:3]);ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)])
 rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);v=(X-C)@R.T;return C,R,v[:,:2]/np.maximum(v[:,2:],.1)*a[6]+[600,400]
def err(a):return ((model(a)[2][tr]-U[tr])/np.array([1.0,1.0,1.3,1.8,1.5,1.5])[:,None]).ravel()
fits=[least_squares(err,[x,-1.5,z,yaw,8,0,1150],bounds=(lo,hi),loss='soft_l1',f_scale=4,max_nfev=350) for x in [-35,0,25] for z in [205,245,290] for yaw in [235,260]]
fit=min(fits,key=lambda a:a.cost);a=fit.x;C,R,uv=model(a);e=np.linalg.norm(uv-U,axis=1)
rep={'source':'Balon Greyjoy, 20191112 HSBC Building Bund walkway-1.jpg, CC0','cameraWorldM':C.tolist(),'R':R.tolist(),'K':[[float(a[6]),0,600],[0,float(a[6]),400],[0,0,1]],'size':[1200,800],'focalPx':float(a[6]),'attitudeDeg':a[3:6].tolist(),'trainingMedianPx':float(np.median(e[tr])),'reservedMedianPx':float(np.median(e[te])),'points':[dict(key=k,sourcePx=u.tolist(),projectedPx=v.tolist(),errorPx=float(w),role='train' if i<6 else 'reserve') for i,(k,u,v,w) in enumerate(zip(keys,U,uv,e))],'limits':'Historical street-level source, camera focal and crop approximate, some landmark uncertainty. No use as whole-photo independent evaluation, no claim of walkable upper location.'};rep['candidate']=bool(rep['trainingMedianPx']<6 and rep['reservedMedianPx']<12)
(out/'hsbc-walk-1-calibration-597-private.json').write_text(json.dumps(rep,indent=2))
im=ImageOps.exif_transpose(Image.open(out/'hsbc-walk-1.jpg')).convert('RGB').resize((1200,800));d=ImageDraw.Draw(im)
for i,(k,u,v,w) in enumerate(zip(keys,U,uv,e)):
 d.ellipse((u[0]-4,u[1]-4,u[0]+4,u[1]+4),outline='white',width=1);d.ellipse((v[0]-4,v[1]-4,v[0]+4,v[1]+4),outline='green' if i<6 else 'magenta',width=2);d.line((*u,*v),fill='white');d.text((u[0]+6,u[1]+6),f'{k} {w:.1f}',fill='white',stroke_width=1,stroke_fill='black')
im.save(out/'hsbc-walk-1-calibration-597-overlay-private.jpg',quality=94)
print(json.dumps({k:v for k,v in rep.items() if k!='points'},indent=2));print([(k,round(w,2)) for k,w in zip(keys,e)])
