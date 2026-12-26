"""Licenced 2025 actual near-shore north-facing photograph. Structural
camera calibration with measured Customs/HSBC and Peace/Bank controls.
Independent reserved landmarks are checked; no geometry change or exact
photometry inferred from a partial/failed fit."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387');d=p/'floodwall-night-1196'
def read(f):return json.load(open(p/f))
a=read('customs-south-clock-592/tower-shell-fit-611-private.json')['fit']['cornerXYZ'];b=read('customs-south-clock-592/lower-shaft-fit-612-private.json')['cornerXYZ'];f=read('customs-south-clock-592/flagpole-fit-625-private.json');h=read('hsbc-dome-619/finial-fit-633-private.json');l=read('hsbc-dome-619/lantern-ring-fit-621-private.json');D=read('west-landmarks-483-fit.json');N=read('north-landmarks-575/landmarks-fit-private.json')
def point(v,k):return [v['centerXZ'][0],v[k],v['centerXZ'][1]]
W=dict(a);W.update({'shaft-'+k:v for k,v in b.items()});W.update({'clock-E':D['customsFrontClockCenter']['worldM'],'clock-S':read('customs-south-clock-592/south-clock-fit-private.json')['worldM'],'flag-top':[f['axisXZ'][0],f['topY'],f['axisXZ'][1]],'flag-base':[f['axisXZ'][0],f['baseY'],f['axisXZ'][1]],'HSBC-star':point(h,'starCenterY'),'HSBC-ring':point(l,'ringHeightM'),'HSBC-lantern-base':D['hsbcLanternBase']['worldM']});W.update({k:v['worldM'] for k,v in N.items()})
obs={'clock-S':(259,390),'clock-E':(294,392),'SW-upper':(237,364),'SE-upper':(282,354),'NE-upper':(305,365),'SE-lower':(283,417),'NE-lower':(308,421),'shaft-SW-top':(229,429),'shaft-SE-top':(285,423),'shaft-NE-top':(314,433),'flag-top':(269,239),'flag-base':(269,305),'HSBC-star':(22,344),'HSBC-ring':(24,406),'HSBC-lantern-base':(25,414),'peaceEastRoofSouthCorner':(789,506),'peaceEastRoofNorthCorner':(847,507),'peaceLanternBaseRoofPeak':(817,454),'peaceHotelLanternTop':(817,431),'bankChinaEastRoofSouthCorner':(846,465),'bankChinaEastRoofNorthCorner':(941,465)}
res=['clock-E','NE-upper','shaft-SE-top','flag-base','HSBC-ring','peaceLanternBaseRoofPeak','bankChinaEastRoofNorthCorner'];names=list(obs);X=np.array([W[k] for k in names]);U=np.array(list(obs.values()),float);tr=np.array([n not in res for n in names]);im=Image.open(d/'context-01.jpg').convert('RGB').resize((1500,1000));cx,cy=750.,500.;f0=75/43.267*np.hypot(1500,1000)
def project(a):
 C=a[:3];ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);rot=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);Z=(X-C)@rot.T;xy=Z[:,:2]/np.maximum(Z[:,2:],.15);xy*=1+a[7]*np.sum(xy*xy,axis=1,keepdims=True);return xy*a[6]+[cx,cy],rot
def fun(a):return np.r_[(project(a)[0][tr]-U[tr]).ravel(),a[7]*35,(a[6]-f0)*.008,(a[1]-1.8)*.4]
lo=[20,-6,160,-175,-20,-10,f0*.6,-.18];hi=[160,20,550,-65,25,10,f0*1.5,.18];sol=[]
for x in [45,70,105,145]:
 for z in [210,300,400,480]:
  yaw=float(np.rad2deg(np.arctan2(50-z,-45-x)));sol.append(least_squares(fun,[x,2,z,np.clip(yaw,-174,-66),4,0,f0,0],bounds=(lo,hi),loss='soft_l1',f_scale=3,max_nfev=700))
a1=min(sol,key=lambda s:s.cost).x;uv,R=project(a1);e=np.linalg.norm(uv-U,axis=1)
q={'source':'https://commons.wikimedia.org/wiki/File:Bund_at_night_Shanghai.jpg','license':'CC BY 4.0','size':[1500,1000],'cameraWorldM':a1[:3].tolist(),'R':R.tolist(),'K':[[float(a1[6]),0,cx],[0,float(a1[6]),cy],[0,0,1]],'radialK1':float(a1[7]),'trainMedianPx':float(np.median(e[tr])),'reservedMedianPx':float(np.median(e[~tr])),'reservedMaxPx':float(np.max(e[~tr])),'fitControls':int(tr.sum()),'reserveControls':int((~tr).sum()),'fitAccepted':bool(np.median(e[tr])<7 and np.median(e[~tr])<10 and np.max(e[~tr])<22),'points':[{'name':n,'observed':u.tolist(),'projected':v.tolist(),'errorPx':float(er),'role':'training' if t else 'reserve'} for n,u,v,er,t in zip(names,U,uv,e,tr)]}
print(a1,[(n,round(v,1)) for n,v in zip(names,e)])
(d/'registration-longitudinal-1204-private.json').write_text(json.dumps(q,indent=2));pub={k:v for k,v in q.items() if k not in ('R','K','cameraWorldM','radialK1','points')};pub['limits']='EXIF 75 mm equivalent weak focal prior, no GPS. Manual historic controls, accepted only if independent landmarks agree. Not an independently verified eye-height walk pose until camera y and rail position validated.';(d/'registration-longitudinal-1204-public.json').write_text(json.dumps(pub,indent=2))
dr=ImageDraw.Draw(im)
for n,u,v,t in zip(names,U,uv,tr):
 dr.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white',width=2);dr.ellipse((v[0]-4,v[1]-4,v[0]+4,v[1]+4),outline='lime' if t else 'magenta',width=2);dr.line((*u,*v),fill='white');dr.text((u[0]+6,u[1]-8),n,fill='white',stroke_width=1,stroke_fill='black')
im.save(d/'registration-longitudinal-1204-private.jpg',quality=94);print(pub)
