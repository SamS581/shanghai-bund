"""Geometry-only camera registration of modern independently licensed CC0
views. Do not train materials on these photos. Manual feature locations
are on 1200 px wide derivatives; separate landmarks are reserved."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387');d=p/'modern-west-night-1187'
def read(f):return json.load(open(p/f))
a=read('customs-south-clock-592/tower-shell-fit-611-private.json')['fit']['cornerXYZ']
b=read('customs-south-clock-592/lower-shaft-fit-612-private.json')['cornerXYZ']
f=read('customs-south-clock-592/flagpole-fit-625-private.json')
h=read('hsbc-dome-619/finial-fit-633-private.json')
l=read('hsbc-dome-619/lantern-ring-fit-621-private.json')
D=read('west-landmarks-483-fit.json')
def point(v,k):return [v['centerXZ'][0],v[k],v['centerXZ'][1]]
W=dict(a);W.update({'shaft-'+k:v for k,v in b.items()})
W.update({'clock-E':D['customsFrontClockCenter']['worldM'],'clock-S':read('customs-south-clock-592/south-clock-fit-private.json')['worldM'],'clock-N':read('customs-north-clock-598/north-clock-fit-private.json')['worldM'],'flag-top':[f['axisXZ'][0],f['topY'],f['axisXZ'][1]],'flag-base':[f['axisXZ'][0],f['baseY'],f['axisXZ'][1]],'HSBC-star':point(h,'starCenterY'),'HSBC-ped-top':point(h,'pedestalTopY'),'HSBC-ring':point(l,'ringHeightM'),'HSBC-lantern-base':D['hsbcLanternBase']['worldM']})
configs=[
([65,2,285],66,{'clock-E':(939,218),'clock-S':(897,220),'SE-upper':(913,181),'SW-upper':(881,190),'NE-upper':(955,189),'SE-lower':(915,247),'NE-lower':(954,253),'shaft-SE-top':(915,261),'shaft-NE-top':(967,264),'shaft-SW-top':(872,259),'flag-top':(915,55),'flag-base':(916,125),'HSBC-star':(524,176),'HSBC-ped-top':(525,214),'HSBC-ring':(524,240),'HSBC-lantern-base':(524,251)},['clock-S','NE-upper','shaft-SE-top','flag-base','HSBC-ped-top']),
([-8,2,-163],37,{'clock-E':(920,215),'clock-N':(962,215),'SE-upper':(885,183),'NE-upper':(952,175),'NW-upper':(968,190),'SE-lower':(883,252),'NE-lower':(960,248),'shaft-SE-top':(879,267),'shaft-NE-top':(965,261),'shaft-NW-top':(982,287),'flag-top':(919,25),'flag-base':(922,107),'HSBC-star':(443,296),'HSBC-ped-top':(443,328),'HSBC-ring':(443,350),'HSBC-lantern-base':(442,362)},['clock-N','SE-upper','shaft-NE-top','flag-base','HSBC-ped-top'])]
out=[]
for i,(gps,eq,obs,res) in enumerate(configs):
 im=Image.open(d/f'west-{i:02d}.jpg').convert('RGB');sz=(1200,round(im.height*1200/im.width));im=im.resize(sz);cx,cy=np.array(sz)/2
 f0=eq/43.267*np.hypot(*sz)
 names=list(obs);X=np.array([W[n] for n in names]);U=np.array(list(obs.values()),float);tr=np.array([n not in res for n in names])
 def proj(a):
  C=a[:3];ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);Z=(X-C)@R.T;xy=Z[:,:2]/np.maximum(Z[:,2:],.15);xy*=1+a[7]*np.sum(xy*xy,axis=1,keepdims=True);return xy*a[6]+[cx,cy],R
 def fun(a):return np.r_[(proj(a)[0][tr]-U[tr]).ravel(),(a[6]-f0)*.003,a[7]*20,(a[1]-2)*.4,(a[0]-gps[0])*.03,(a[2]-gps[2])*.03]
 lo=[-25,-8,-300,-235,-35,-12,f0*.45,-.25];hi=[420,18,450,235,45,12,f0*2.5,.25];sol=[]
 for x in [50,100,180,260,350]:
  for z in ([200,280,350] if i==0 else [-180,-50,20]):
   yaw=np.rad2deg(np.arctan2(145-z,-55-x));init=[x,2,z,yaw,8,0,f0,0]
   sol.append(least_squares(fun,init,bounds=(lo,hi),loss='soft_l1',f_scale=3,max_nfev=650))
 a1=min(sol,key=lambda s:s.cost).x;uv,R=proj(a1);e=np.linalg.norm(uv-U,axis=1)
 q={'index':i,'size':list(sz),'cameraWorldM':a1[:3].tolist(),'R':R.tolist(),'K':[[float(a1[6]),0,cx],[0,float(a1[6]),cy],[0,0,1]],'radialK1':float(a1[7]),'trainMedianPx':float(np.median(e[tr])),'reservedMedianPx':float(np.median(e[~tr])),'reservedMaxPx':float(np.max(e[~tr])),'fitControls':int(tr.sum()),'reserveControls':int((~tr).sum()),'points':[{'name':n,'observed':u.tolist(),'projected':v.tolist(),'errorPx':float(er),'role':'training' if t else 'reserved'} for n,u,v,er,t in zip(names,U,uv,e,tr)]}
 q['fitAccepted']=bool(q['trainMedianPx']<7 and q['reservedMedianPx']<10 and q['reservedMaxPx']<22)
 out.append(q)
 dr=ImageDraw.Draw(im)
 for n,u,v,t in zip(names,U,uv,tr):
  dr.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white',width=2);dr.ellipse((v[0]-4,v[1]-4,v[0]+4,v[1]+4),outline='lime' if t else 'magenta',width=2);dr.line((*u,*v),fill='white');dr.text((u[0]+6,u[1]-8),n,fill='white',stroke_width=1,stroke_fill='black')
 im.save(d/f'west-{i:02d}-registration-private.jpg',quality=94)
 print(i,a1, q['trainMedianPx'],q['reservedMedianPx'],q['reservedMaxPx'],[(n,round(t,1)) for n,t in zip(names,e)])
(d/'registration-1187-private.json').write_text(json.dumps(out,indent=2))
pub=[{k:v for k,v in q.items() if k not in ('points','R','K','cameraWorldM','radialK1')} for q in out]
(d/'registration-1187-public.json').write_text(json.dumps({'views':pub,'limits':'Geometry-only approximate manual structural controls, 1200 px width; GPS weak prior and uncertain camera height. Both photos reserved in entirety for appearance validation; no RGB material fitting.'},indent=2))
