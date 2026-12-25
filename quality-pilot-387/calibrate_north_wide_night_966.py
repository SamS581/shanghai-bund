"""Wide 2026 river photo independent feature pose trial. Unlike #4, the
wide image spans north/central/south buildings and permits a better test
of our geodetic prior. Never reuse an unsuccessful pose as texture geometry."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387');d=p/'night-new-960'
D=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'));D.update(json.load(open(p/'west-landmarks-483-fit.json')))
D['correctedBundCrownCenter']={'worldM':[-296.1294061742328,198.78153964351918,573.4202041274635]}
obs={'bankChinaEastRoofSouthCorner':[1025,201],'bankChinaEastRoofNorthCorner':[1110,183],'peaceHotelLanternTop':[957,202],'peaceLanternBaseRoofPeak':[957,230],'peaceEastRoofSouthCorner':[916,299],'peaceEastRoofNorthCorner':[962,293],'customsFrontClockCenter':[240,361],'customsNorthClockCenter':[262,362],'customsFlagpoleBase':[254,320],'hsbcLanternBase':[151,399],'correctedBundCrownCenter':[332,221]}
keys=list(obs);U=np.array(list(obs.values()),float);X=np.array([D[k]['worldM'] for k in keys]);W,H=1800,785
tr=np.array([0,1,2,4,6,8,9]);te=np.array([3,5,7,10]);gps=np.array([(121.486733-121.48613468)*95183.2,(31.23969986-31.243733)*111324.7])
def camera(a):
 C=np.array(a[:3]);ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);v=(X-C)@R.T;return C,R,v[:,:2]/v[:,2:]*a[6]+[W/2,H/2]
def residual(a):
 uv=camera(a)[2];prior=np.array([(a[0]-gps[0])/60,(a[2]-gps[1])/60,(a[1]+1)/5,a[5]/4]);return np.r_[(uv[tr]-U[tr]).ravel()/3,prior]
lo=[gps[0]-150,-5,gps[1]-150,80,-15,-8,400];hi=[gps[0]+150,10,gps[1]+150,175,22,8,6500]
fits=[least_squares(residual,[x,-1,z,az,4,0,f],bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=500) for x in [gps[0],gps[0]+80] for z in [gps[1],gps[1]+80] for az in [115,140] for f in [1500,3000]]
a=min(fits,key=lambda a:a.cost).x;C,R,V=camera(a);e=np.linalg.norm(V-U,axis=1)
rep={'source':'DvTor8303 2026 CC0 wide #3','size':[W,H],'cameraWorldM':C.tolist(),'gpsPriorXZ':gps.tolist(),'rotationWorldToCamera':R.tolist(),'focalPx':float(a[6]),'trainingMedianPx':float(np.median(e[tr])),'reservedMedianPx':float(np.median(e[te])),'points':[{'key':k,'observedPx':u.tolist(),'projectedPx':v.tolist(),'errorPx':float(q),'role':'train' if i in tr else 'reserve'} for i,(k,u,v,q) in enumerate(zip(keys,U,V,e))]}
rep['gpsDisagreementM']=float(np.linalg.norm(C[[0,2]]-gps))
rep['maxReservedErrorPx']=float(e[te].max())
rep['accepted']=bool(rep['trainingMedianPx']<7 and rep['reservedMedianPx']<10 and rep['maxReservedErrorPx']<15 and rep['gpsDisagreementM']<30)
rep['limits']='Wide view boat pose from previously measured but approximate landmark geometry. Current lighting can be referenced even if pose rejected; no identity or exact crowd reconstruction.'
(d/'wide-pose-966-public.json').write_text(json.dumps(rep,indent=2));im=Image.open(d/'dvtor-2026-3.jpg').resize((W,H));g=ImageDraw.Draw(im)
for i,(u,v,q) in enumerate(zip(U,V,e)):
 g.ellipse((u[0]-4,u[1]-4,u[0]+4,u[1]+4),outline='white',width=2);g.ellipse((v[0]-4,v[1]-4,v[0]+4,v[1]+4),outline='lime' if i in tr else 'magenta',width=2);g.line((*u,*v),fill='white');g.text((v[0]+5,v[1]-7),f'{i}:{q:.1f}',fill='white',stroke_width=1,stroke_fill='black')
im.save(d/'wide-pose-966-proof-private.jpg',quality=94);print(rep)
