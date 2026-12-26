"""Independent 2025 CC0 close Customs look. Fit camera against measured
architectural controls; reserve geographically separate clock/corner/window
landmarks. This is a candidate registration, not a whole-photo test if
used to train material later."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-night-context-1158';o=p/'customs-cc0-night-1165';o.mkdir(exist_ok=True)
r=p/'customs-south-clock-592';A=json.load(open(r/'tower-shell-fit-611-private.json'))['fit']['cornerXYZ'];B=json.load(open(r/'lower-shaft-fit-612-private.json'))['cornerXYZ'];F=json.load(open(r/'flagpole-fit-625-private.json'));east=np.array(json.load(open(p/'customs-front-661/window-axes-662-private.json'))['windowStripWorldM']);north=np.array(json.load(open(p/'customs-side-672/north-side-axes-673-private.json'))['windowWorldM']);clockE=np.array(json.load(open(p/'west-landmarks-483-fit.json'))['customsFrontClockCenter']['worldM']);clockN=np.array(json.load(open(p/'customs-north-clock-598/north-clock-fit-private.json'))['worldM'])
X=list(east[:,0])+[clockE,clockN,north[0,0],[F['axisXZ'][0],F['topY'],F['axisXZ'][1]],[F['axisXZ'][0],F['baseY'],F['axisXZ'][1]],A['SE-upper'],A['NE-upper'],A['NW-upper'],A['SE-lower'],A['NE-lower'],B['SE-top'],B['NE-top'],B['NW-top']]
U=[[359,609],[397,603],[420,598],[445,592],[470,588],[496,582],[542,575],[520,333],[575,336],[606,577],[571,133],[563,219],[502,298],[543,283],[608,303],[496,372],[541,359],[479,394],[535,378],[618,404]]
names=[f'east-strip-{i}' for i in range(7)]+['east-clock','north-clock','north-near-strip','flag-top','flag-base','SE-clock-upper','NE-clock-upper','NW-clock-upper','SE-clock-lower','NE-clock-lower','SE-shaft-top','NE-shaft-top','NW-shaft-top']
X=np.array(X);U=np.array(U,dtype=float);reserve=[1,5,8,11,14,17];tr=np.ones(len(X),bool);tr[reserve]=False
f0=1500*19/22.3
def proj(a):
 C=a[:3];ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);Z=(X-C)@R.T;xy=Z[:,:2]/np.maximum(Z[:,2:],.15);xy*=1+a[7]*np.sum(xy*xy,axis=1,keepdims=True);return xy*a[6]+[750,500],R
def fun(a):return np.r_[(proj(a)[0][tr]-U[tr]).ravel(),(a[6]-f0)*.015,a[7]*30,(a[1]-1.5)*.4]
lo=[-42,-7,-30,100,-10,-12,f0*.8,-.16];hi=[115,9,108,180,50,12,f0*1.2,.16]
sol=[]
for x in [-14,10,35,65]:
 for z in [0,35,65,90]:
  yaw=np.rad2deg(np.arctan2(114-z,-55-x))
  a=[x,1.5,z,np.clip(yaw,101,179),18,0,f0,0.]
  sol.append(least_squares(fun,a,bounds=(lo,hi),loss='soft_l1',f_scale=3.5,max_nfev=500))
a=min(sol,key=lambda x:x.cost).x;uv,R=proj(a);e=np.linalg.norm(uv-U,axis=1);r1={'source':'https://commons.wikimedia.org/wiki/File:The_Bund_by_night_20250503-2.jpg','cameraWorldM':a[:3].tolist(),'R':R.tolist(),'K':[[float(a[6]),0,750],[0,float(a[6]),500],[0,0,1]],'radialK1':float(a[7]),'size':[1500,1000],'trainMedianPx':float(np.median(e[tr])),'reservedMedianPx':float(np.median(e[reserve])),'reservedMaxPx':float(np.max(e[reserve])),'points':[{'name':n,'observed':u.tolist(),'projected':v.tolist(),'errorPx':float(er),'role':'training' if t else 'reserved'} for n,u,v,er,t in zip(names,U,uv,e,tr)],'limits':'Approximate manual corner/strip landmarks measured on CC0 source. Bloom and architectural geometry uncertainty. If material is trained, this source no longer qualifies as whole-photo reserve.'}
(o/'registration-1165-private.json').write_text(json.dumps(r1,indent=2));pub={k:r1[k] for k in ('source','trainMedianPx','reservedMedianPx','reservedMaxPx','limits')};pub['fitControls']=int(tr.sum());pub['reserveControls']=len(reserve);pub['fitAccepted']=bool(pub['trainMedianPx']<6.5 and pub['reservedMedianPx']<10 and pub['reservedMaxPx']<20);(o/'registration-1165-public.json').write_text(json.dumps(pub,indent=2));print(json.dumps(pub,indent=2));print('camera',a,'errors',[(n,round(t,1)) for n,t in zip(names,e)])
im=Image.open(d/'context-original-09.jpg').convert('RGB').resize((1500,1000));dr=ImageDraw.Draw(im)
for i,(u,v) in enumerate(zip(U,uv)):
 dr.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white',width=2);dr.ellipse((v[0]-4,v[1]-4,v[0]+4,v[1]+4),outline='lime' if tr[i] else 'magenta',width=2);dr.line((*u,*v),fill='white');dr.text((u[0]+6,u[1]-10),names[i],fill='white',stroke_width=1,stroke_fill='black')
im.crop((300,90,785,805)).save(o/'registration-1165-overlay-private.jpg',quality=95)
