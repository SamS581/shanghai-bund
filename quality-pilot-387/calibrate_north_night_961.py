"""GPS constrained calibration for DvTor8303's 2026 CC0 river photograph.
Known geometry comes from prior dusk training points; reserve fixed landmarks
rather than fitting texture placement to all controls. Camera is on a boat
outside the target walk and not an eye-height route validation photo."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'night-new-960'
D=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'))
obs={
 'bankChinaEastRoofSouthCorner':[680,259],
 'bankChinaEastRoofNorthCorner':[913,211],
 'peaceHotelLanternTop':[435,256],
 'peaceLanternBaseRoofPeak':[438,334],
 'peaceEastRoofSouthCorner':[314,535],
 'peaceEastRoofNorthCorner':[450,520]
}
keys=list(obs);U=np.array(list(obs.values()),float);X=np.array([D[k]['worldM'] for k in keys]);W,H=1800,1316
# Known public GPS, approximate local geodetic conversion established previously.
gps=np.array([(121.486733-121.48613468)*95183.2,(31.23969986-31.243733)*111324.7])
tr=np.array([0,1,2,4]);te=np.array([3,5]);f0=W*73/36
def camera(a):
 C=np.array(a[:3]);ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);v=(X-C)@R.T;return C,R,v[:,:2]/v[:,2:]*a[6]+[W/2,H/2]
def residual(a):
 uv=camera(a)[2];prior=np.array([(a[0]-gps[0])/8,(a[2]-gps[1])/8,(a[1]+1)/4,a[5]/2,(a[6]-f0)/2000]);return np.r_[(uv[tr]-U[tr]).ravel()/2,prior]
lo=[gps[0]-28,-4.0,gps[1]-28,95,-8,-5,2200];hi=[gps[0]+28,6,gps[1]+28,165,25,5,12000]
fits=[]
for az in [115,125,138]:
 for f in [3650,5500,7500,10000]:
  a=least_squares(residual,[gps[0],-1,gps[1],az,8,0,f],bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=400);fits.append(a)
a=min(fits,key=lambda a:a.cost).x;C,R,V=camera(a);err=np.linalg.norm(V-U,axis=1)
rep={'source':'DvTor8303, Shanghai Bund at night 20260417 (4).jpg, CC0','nativeSize':[4050,2960],'size':[W,H],'cameraWorldM':C.tolist(),'gpsPriorXZ':gps.tolist(),'rotationWorldToCamera':R.tolist(),'focalPx':float(a[6]),'medianTrainingPx':float(np.median(err[tr])),'reservedMedianPx':float(np.median(err[te])),'points':[{'key':k,'observedPx':u.tolist(),'projectedPx':v.tolist(),'errorPx':float(e),'role':'train' if i in tr else 'reserve'} for i,(k,u,v,e) in enumerate(zip(keys,U,V,err))],'limits':'Two reserve landmarks, known GPS prior and approximate source focal; not a same-eye-height view. Unknown digital-crop principal point, actual relief incomplete. Candidate only until adequate reserve fit.'}
rep['accepted']=bool(rep['medianTrainingPx']<7 and rep['reservedMedianPx']<9)
(d/'dvtor-4-pose-961-public.json').write_text(json.dumps(rep,indent=2))
im=Image.open(d/'dvtor-2026-4.jpg').convert('RGB').resize((W,H));dr=ImageDraw.Draw(im)
for i,(u,v,e) in enumerate(zip(U,V,err)):
 dr.ellipse((u[0]-5,u[1]-5,u[0]+5,u[1]+5),outline='white',width=2);dr.ellipse((v[0]-5,v[1]-5,v[0]+5,v[1]+5),outline='lime' if i in tr else 'magenta',width=3);dr.line((*u,*v),fill='white',width=1);dr.text((u[0]+12,u[1]-12),f'{keys[i]} {e:.1f}px',fill='white',stroke_width=1,stroke_fill='black')
im.save(d/'dvtor-4-pose-961-proof-private.jpg',quality=94);print(rep)
