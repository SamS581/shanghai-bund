"""Register a new licensed Dec 2025 opposite-bank photo solely on existing
structural geometry. No GPS/EXIF focal reported. Reserve independent
landmarks and reject if visible control fit is poor. Photo remains a
training candidate, never an independent 2026 appearance test."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387');d=p/'floodwall-night-1196'
def read(f):return json.load(open(p/f))
a=read('customs-south-clock-592/tower-shell-fit-611-private.json')['fit']['cornerXYZ'];b=read('customs-south-clock-592/lower-shaft-fit-612-private.json')['cornerXYZ'];f=read('customs-south-clock-592/flagpole-fit-625-private.json');h=read('hsbc-dome-619/finial-fit-633-private.json');l=read('hsbc-dome-619/lantern-ring-fit-621-private.json');D=read('west-landmarks-483-fit.json');bc=read('bund-center-871/fit-872-public.json')
def point(v,k):return [v['centerXZ'][0],v[k],v['centerXZ'][1]]
W=dict(a);W.update({'shaft-'+k:v for k,v in b.items()});W.update({'clock-E':D['customsFrontClockCenter']['worldM'],'clock-N':read('customs-north-clock-598/north-clock-fit-private.json')['worldM'],'flag-top':[f['axisXZ'][0],f['topY'],f['axisXZ'][1]],'flag-base':[f['axisXZ'][0],f['baseY'],f['axisXZ'][1]],'HSBC-star':point(h,'starCenterY'),'HSBC-ped-top':point(h,'pedestalTopY'),'HSBC-ring':point(l,'ringHeightM'),'HSBC-lantern-base':D['hsbcLanternBase']['worldM'],'BundCenter-crown-center':point(bc,'highestPetalHeightM')})
obs={'clock-E':(1196,489),'clock-N':(1226,489),'SE-upper':(1175,465),'NE-upper':(1219,457),'NW-upper':(1233,470),'SE-lower':(1175,512),'NE-lower':(1223,508),'shaft-SE-top':(1167,524),'shaft-NE-top':(1231,519),'shaft-NW-top':(1243,530),'flag-top':(1200,354),'flag-base':(1203,414),'HSBC-star':(872,506),'HSBC-ped-top':(872,528),'HSBC-ring':(872,549),'HSBC-lantern-base':(872,558),'BundCenter-crown-center':(318,188)}
res=['clock-N','SE-upper','shaft-NE-top','flag-base','HSBC-ped-top','BundCenter-crown-center'];names=list(obs);X=np.array([W[n] for n in names]);U=np.array(list(obs.values()),float);tr=np.array([n not in res for n in names]);im=Image.open(d/'context-00.png').convert('RGB').resize((1500,1000));cx,cy=750.,500.
def project(a):
 C=a[:3];ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);rot=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);Z=(X-C)@rot.T;xy=Z[:,:2]/np.maximum(Z[:,2:],.15);xy*=1+a[7]*np.sum(xy*xy,axis=1,keepdims=True);return xy*a[6]+[cx,cy],rot
def fit(tr,includeCrown=False):
 def fun(a):
  uv,_=project(a)
  return np.r_[((uv[tr]-U[tr])*np.where(np.array(names)[tr,None]=='BundCenter-crown-center',.3,1.)).ravel(),a[7]*25,(a[1]-2)*.25,(a[0]-500)*.003]
 lo=[85,-7,-450,-235,-20,-12,900,-.25];hi=[1050,20,600,235,30,12,7500,.25];sol=[]
 for x in [150,300,500,750,950]:
  for z in [-250,-70,70,260]:
   yaw=np.rad2deg(np.arctan2(160-z,-55-x));init=[x,2,z,yaw,4,0,2000,0];sol.append(least_squares(fun,init,bounds=(lo,hi),loss='soft_l1',f_scale=3,max_nfev=700))
 return min(sol,key=lambda s:s.cost).x
tr[names.index('BundCenter-crown-center')]=True;a1=fit(tr);uv,R=project(a1);E=np.linalg.norm(uv-U,axis=1);print('Initial',a1,[(n,round(v,1)) for n,v in zip(names,E)])
# Crown center is a weak inferred silhouette, not an individual point.
# Include it as a broad weak long-baseline constraint, report separately. Other fixed
# geometry controls decide whether the local tower/shoreline fit is usable.
reserved=np.array([n in res and n!='BundCenter-crown-center' for n in names]);q={'size':[1500,1000],'cameraWorldM':a1[:3].tolist(),'R':R.tolist(),'K':[[float(a1[6]),0,cx],[0,float(a1[6]),cy],[0,0,1]],'radialK1':float(a1[7]),'trainMedianPx':float(np.median(E[tr])),'reservedMedianPx':float(np.median(E[reserved])),'reservedMaxPx':float(np.max(E[reserved])),'crownWeakFitResidualPx':float(E[names.index('BundCenter-crown-center')]),'fitControls':int(tr.sum()),'reserveControls':int(reserved.sum()),'fitAccepted':bool(np.median(E[tr])<7 and np.median(E[reserved])<10 and np.max(E[reserved])<22),'points':[{'name':n,'observed':u.tolist(),'projected':v.tolist(),'errorPx':float(er),'role':'training' if t else 'reserve'} for n,u,v,er,t in zip(names,U,uv,E,tr)]}
(d/'registration-1196-private.json').write_text(json.dumps(q,indent=2));pub={k:v for k,v in q.items() if k not in ('R','K','cameraWorldM','radialK1','points')};pub['limits']='No EXIF camera prior, constrained historic landmarks and weak long-baseline crown. Approximate crown center weighted weakly as a long-baseline control. Floodwall alignment must be independently checked against visible source top/base, no survey claim.';(d/'registration-1196-public.json').write_text(json.dumps(pub,indent=2))
dr=ImageDraw.Draw(im)
for n,u,v,t in zip(names,U,uv,tr):
 dr.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white',width=2);dr.ellipse((v[0]-4,v[1]-4,v[0]+4,v[1]+4),outline='lime' if t else 'magenta',width=2);dr.line((*u,*v),fill='white');dr.text((u[0]+6,u[1]-8),n,fill='white',stroke_width=1,stroke_fill='black')
im.save(d/'registration-1196-overlay-private.jpg',quality=94);print(pub)
