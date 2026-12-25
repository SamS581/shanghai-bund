"""Estimate current licensed 2025 historic-bank night photo pose with explicit
static feature landmarks. Lens EXIF 75mm equivalent, constrain attitude and
centers; separate reserved landmarks. Do not embed until verified."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');out=p/'commons-walk-572'
D=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'));D.update(json.load(open(p/'west-landmarks-483-fit.json')))
obs={
 'customsFlagpoleBase':(216,246),
 'customsFrontClockCenter':(236,313),
 'hsbcLanternBase':(18.5,320),
 'peaceHotelLanternTop':(653.5,343.5),
 'peaceLanternBaseRoofPeak':(654.5,359.5),
 'bankChinaEastRoofSouthCorner':(715,369),
 'bankChinaEastRoofNorthCorner':(756,370),
 'bankChinaSouthRoofWestCorner':(671,370),
 'peaceEastRoofSouthCorner':(655,400),
 'peaceEastRoofNorthCorner':(679,402)
}
keys=list(obs);X=np.array([D[k]['worldM'] for k in keys]);U=np.array(list(obs.values()));tr=np.arange(6);te=np.arange(6,10)
lo=[15,-3,315,205,-4,-4,2450];hi=[450,8,1200,275,18,4,2600]
def model(a):
 C=np.array(a[:3]);ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)])
 rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);p=(X-C)@R.T;return C,R,p[:,:2]/np.maximum(p[:,2:],.1)*a[6]+[600,400]
def err(a):return ((model(a)[2][tr]-U[tr])/np.array([1.,1.,1.8,1.3,1.3,2.0])[:,None]).ravel()
fits=[least_squares(err,[x,1,z,yaw,3.,0,2500],bounds=(lo,hi),loss='soft_l1',f_scale=4,max_nfev=350) for x in [100,250] for z in [450,650,850] for yaw in [240,260]]
a=min(fits,key=lambda a:a.cost).x;C,R,uv=model(a);e=np.linalg.norm(uv-U,axis=1)
rep={'source':'Bund at night Shanghai.jpg; Ernest Jourdier CC BY 4.0 (2025)','cameraWorldM':C.tolist(),'R':R.tolist(),'K':[[float(a[6]),0,600],[0,float(a[6]),400],[0,0,1]],'size':[1200,800],'focalPx':float(a[6]),'attitudeDeg':a[3:6].tolist(),'trainingMedianPx':float(np.median(e[tr])),'reservedMedianPx':float(np.median(e[te])),'points':[dict(key=k,sourcePx=u.tolist(),projectedPx=v.tolist(),errorPx=float(w),role='train' if i<6 else 'reserve') for i,(k,u,v,w) in enumerate(zip(keys,U,uv,e))],'limits':'Approximate lens, nighttime bloom and source geometry. Source likely south of current route; fit static architecture only. No scene selection.'}
rep['candidate']=bool(rep['trainingMedianPx']<8 and rep['reservedMedianPx']<12 and np.all(np.abs(a-np.array(lo))>.1) and np.all(np.abs(a-np.array(hi))>.1))
(out/'night-bund-2025-west-calibration-582-constrained-private.json').write_text(json.dumps(rep,indent=2))
im=Image.open(out/'night-bund-2025.jpg').convert('RGB').resize((1200,800));d=ImageDraw.Draw(im)
for i,(k,u,v,w) in enumerate(zip(keys,U,uv,e)):
 d.ellipse((u[0]-4,u[1]-4,u[0]+4,u[1]+4),outline='white',width=2);d.ellipse((v[0]-4,v[1]-4,v[0]+4,v[1]+4),outline='green' if i<6 else 'magenta',width=2);d.line((*u,*v),fill='white');d.text((u[0]+6,u[1]+6),f'{k} {w:.1f}',fill='white',stroke_width=1,stroke_fill='black')
im.save(out/'night-bund-2025-west-calibration-582-constrained-overlay-private.jpg',quality=94)
print(json.dumps({k:v for k,v in rep.items() if k!='points'},indent=2));print([(k,round(w,2)) for k,w in zip(keys,e)])
