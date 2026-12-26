"""A distant, wholly unused 2026 panorama, from southeast of the route.
Use original measured landmark geometry only. Other two wide photographs
are known training duplicates checked by byte hash and cannot be holdouts."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387');d=p/'modern-west-night-1187'
def R(f):return json.load(open(p/f))
n=R('north-landmarks-575/landmarks-fit-private.json')
a=R('customs-south-clock-592/tower-shell-fit-611-private.json')['fit']['cornerXYZ'];f=R('customs-south-clock-592/flagpole-fit-625-private.json');h=R('hsbc-dome-619/finial-fit-633-private.json');l=R('hsbc-dome-619/lantern-ring-fit-621-private.json')
D=R('west-landmarks-483-fit.json')
W={k:v['worldM'] for k,v in n.items()};W.update(a)
W.update({'Customs-east-clock':D['customsFrontClockCenter']['worldM'],'Customs-south-clock':R('customs-south-clock-592/south-clock-fit-private.json')['worldM'],'Customs-flag-top':[f['axisXZ'][0],f['topY'],f['axisXZ'][1]],'Customs-flag-base':[f['axisXZ'][0],f['baseY'],f['axisXZ'][1]],'HSBC-star':[h['centerXZ'][0],h['starCenterY'],h['centerXZ'][1]],'HSBC-ring':[l['centerXZ'][0],l['ringHeightM'],l['centerXZ'][1]]})
obs={'HSBC-star':(172,198),'HSBC-ring':(173,224),'Customs-flag-top':(310,132),'Customs-flag-base':(310,164),'Customs-east-clock':(320,208),'Customs-south-clock':(302,209),'SE-upper':(309,193),'SW-upper':(293,193),'NE-upper':(327,193),'peaceHotelLanternTop':(735,202),'peaceLanternBaseRoofPeak':(735,221),'peaceEastRoofSouthCorner':(716,253),'peaceEastRoofNorthCorner':(756,253),'bankChinaEastRoofSouthCorner':(783,220),'bankChinaEastRoofNorthCorner':(835,228),'bankChinaSouthRoofWestCorner':(765,226)}
res=['HSBC-ring','Customs-south-clock','NE-upper','peaceLanternBaseRoofPeak','peaceEastRoofNorthCorner','bankChinaSouthRoofWestCorner']
names=list(obs);X=np.array([W[n] for n in names]);U=np.array(list(obs.values()),float);tr=np.array([n not in res for n in names]);im=Image.open(d/'west-02.jpg').convert('RGB');sz=(1200,round(im.height*1200/im.width));im=im.resize(sz);cx,cy=np.array(sz)/2;gps=[(121.4943360556-121.48613468)*95183.2,2,(31.23969986-31.22979161)*111324.7];f0=106/43.267*np.hypot(*sz)
def project(a):
 C=a[:3];ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);rot=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);Z=(X-C)@rot.T;xy=Z[:,:2]/np.maximum(Z[:,2:],.15);xy*=1+a[7]*np.sum(xy*xy,axis=1,keepdims=True);return xy*a[6]+[cx,cy],rot
def fun(a):return np.r_[(project(a)[0][tr]-U[tr]).ravel(),(a[6]-f0)*.004,a[7]*25,(a[1]-2)*.3,(a[0]-gps[0])*.01,(a[2]-gps[2])*.01]
sol=[];lo=[350,-7,600,-180,-20,-12,f0*.6,-.22];hi=[1400,18,1800,-80,25,12,f0*1.7,.22]
for x in [600,800,1000]:
 for z in [900,1150,1350]:
  yaw=np.rad2deg(np.arctan2(-z,-80-x));init=[x,2,z,yaw,3,0,f0,0];sol.append(least_squares(fun,init,bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=700))
a1=min(sol,key=lambda v:v.cost).x;uv,rot=project(a1);e=np.linalg.norm(uv-U,axis=1);q={'index':2,'size':list(sz),'cameraWorldM':a1[:3].tolist(),'R':rot.tolist(),'K':[[float(a1[6]),0,cx],[0,float(a1[6]),cy],[0,0,1]],'radialK1':float(a1[7]),'trainMedianPx':float(np.median(e[tr])),'reservedMedianPx':float(np.median(e[~tr])),'reservedMaxPx':float(np.max(e[~tr])),'fitControls':int(tr.sum()),'reserveControls':int((~tr).sum()),'fitAccepted':bool(np.median(e[tr])<5 and np.median(e[~tr])<8 and max(e[~tr])<18),'points':[{'name':n,'observed':u.tolist(),'projected':v.tolist(),'errorPx':float(er),'role':'training' if t else 'reserved'} for n,u,v,er,t in zip(names,U,uv,e,tr)]}
(d/'registration-wide-1188-private.json').write_text(json.dumps(q,indent=2));pub={k:v for k,v in q.items() if k not in ('points','R','K','radialK1','cameraWorldM')};pub['limits']='Geometry only, fixed manual features; no material colors used. GPS is weak prior; distant panorama not walking viewpoint. Two other 2026 wide photographs are byte-identical to earlier material-training sources and excluded from reserves.';(d/'registration-wide-1188-public.json').write_text(json.dumps(pub,indent=2))
dr=ImageDraw.Draw(im)
for n,u,v,t in zip(names,U,uv,tr):
 dr.ellipse((u[0]-2,u[1]-2,u[0]+2,u[1]+2),outline='white',width=1);dr.ellipse((v[0]-3,v[1]-3,v[0]+3,v[1]+3),outline='lime' if t else 'magenta',width=2);dr.line((*u,*v),fill='white');dr.text((u[0]+4,u[1]-7),n,fill='white',stroke_width=1,stroke_fill='black')
im.save(d/'west-02-registration-private.jpg',quality=94);print(a1,pub,[(n,round(v,1)) for n,v in zip(names,e)])
