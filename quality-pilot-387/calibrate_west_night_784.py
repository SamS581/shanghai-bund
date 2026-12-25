"""Calibrate 2024 opposite-bank photograph against separately reconstructed
Customs tower and white frontage. Reserve building-spanning features.
Physical 46mm lens prior, no unobserved geometry inferred from pose alone."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'night-west-783';r=p/'customs-south-clock-592';F=json.load(open(r/'flagpole-fit-625-private.json'));A=json.load(open(r/'tower-shell-fit-611-private.json'))['fit'];B=json.load(open(r/'lower-shaft-fit-612-private.json'));E=json.load(open(p/'west-clock-483-face-report.json'))['frontClockCenterM'];white=json.load(open(p/'white-facade-front-707/window-axes-708-private.json'))['worldM'];W=np.array(white)
data={'flagTop':([F['axisXZ'][0],F['topY'],F['axisXZ'][1]],[4487.,1836.]),'flagBase':([F['axisXZ'][0],F['baseY'],F['axisXZ'][1]],[4488.,1987.]),'eastClock':(E,[4491.,2179.]),'SE-upper':(A['cornerXYZ']['SE-upper'],[4434.,2120.]),'NE-upper':(A['cornerXYZ']['NE-upper'],[4553.,2120.]),'SE-lower':(A['cornerXYZ']['SE-lower'],[4434.,2230.]),'NE-lower':(A['cornerXYZ']['NE-lower'],[4553.,2230.]),'SE shaft top':(B['cornerXYZ']['SE-top'],[4422.,2266.]),'NE shaft top':(B['cornerXYZ']['NE-top'],[4567.,2266.]),'SE shaft bottom':(B['cornerXYZ']['SE-bottom'],[4423.,2356.]),'NE shaft bottom':(B['cornerXYZ']['NE-bottom'],[4567.,2358.])}
u0=[[5468,2698],[5506,2697],[5544,2697],[5582,2696],[5620,2696],[5658,2696],[5697,2695],[5735,2695],[5773,2695]];u1=[[5470,2767],[5508,2767],[5546,2766],[5584,2767],[5622,2767],[5660,2767],[5699,2763],[5737,2763],[5775,2763]]
for i in range(9):
 data[f'white upper {i}']=(W[i,0],u0[i]);data[f'white lower {i}']=(W[i,1],u1[i])
keys=list(data);X=np.array([v[0] for v in data.values()]);U=np.array([v[1] for v in data.values()]);te=np.array([1,4,6,8,10]+[i for i,k in enumerate(keys) if k.endswith((' 2',' 6'))]);tr=np.array([i for i in range(len(keys)) if i not in te])
f=5936*46/36
def project(a):
 C=a[:3];ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);P=(X-C)@R.T;uv=P[:,:2]/P[:,2:]*a[6]+[2968,1978.5];return C,R,uv
def fun(a):
 return np.r_[(project(a)[2][tr]-U[tr]).ravel(),(a[6]-f)/350.,a[1]/20.,a[5]/4.]
lo=[220,-25,-450,135,-12,-8,f*.80];hi=[850,30,600,260,12,8,f*1.2]
sols=[]
for z in (0,200,400,-150):
 a=[450,1,z,195,3,0,f];res=least_squares(fun,a,bounds=(lo,hi),loss='soft_l1',f_scale=4,max_nfev=300);sols.append(res)
a=min(sols,key=lambda r:r.cost).x;C,R,uv=project(a);e=np.linalg.norm(uv-U,axis=1)
rep={'source':'Lloyd Tudor 2024 CC BY-SA 4.0','cameraWorldM':C.tolist(),'R':R.tolist(),'K':[[float(a[6]),0,2968],[0,float(a[6]),1978.5],[0,0,1]],'size':[5936,3957],'attitudeDeg':a[3:6].tolist(),'focalPx':float(a[6]),'trainingMedianPx':float(np.median(e[tr])),'reservedMedianPx':float(np.median(e[te])),'reservedP90Px':float(np.quantile(e[te],.9)),'points':[dict(name=k,worldM=X[i].tolist(),observedPx=U[i].tolist(),projectedPx=uv[i].tolist(),errorPx=float(e[i]),role='reserve' if i in te else 'train') for i,k in enumerate(keys)],'limits':'One photo; existing approximate geometry and nighttime bloom. If residuals large do not use global projection; planar front texture separate.'};(d/'camera-784-private.json').write_text(json.dumps(rep,indent=2)); print({k:v for k,v in rep.items() if k!='points'})
im=Image.open(d/'lloyd-tudor-2024.jpg').convert('RGB').resize((1484,989)); dr=ImageDraw.Draw(im)
for i,(u,v) in enumerate(zip(U,uv)):
 u=u/4;v=v/4;dr.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white');dr.ellipse((v[0]-3,v[1]-3,v[0]+3,v[1]+3),outline='lime' if i in tr else 'magenta');dr.line((*u,*v),fill='white',width=1)
im.save(d/'camera-784-overlay-private.jpg',quality=92)
