"""Fit actual east main body facade's two vertical corners and two horizontal
cornice levels on the measured window-strip orientation. Values from native
training photos; no independent holdout enters fit."""
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/customs-front-661');m=json.load(open(p/'main-facade-663-report-private.json'));C=np.array(m['planeCenterXZ']);ang=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(ang),np.sin(ang)]);N=np.array([np.sin(ang),-np.cos(ang)]);M={int(q['key'].split('-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']}
# left upper, right upper, left lower, right lower: actual masonry/cornice junctions.
obs={20:[(610,655),(823,613),(610,779),(823,771)],120:[None,(968,612),None,None],170:[(587,612),(863,655),(587,776),None],195:[(621,628),(824,658),(620,765),(824,778)],220:[(646,640),(802,667),(646,758),(804,766)]}
def xyz(x):
 e,n0,n1,Y1,Y0=x;return np.array([[(C+e*E+n*N)[0],y,(C+e*E+n*N)[1]] for n,y in [(n0,Y1),(n1,Y1),(n0,Y0),(n1,Y0)]])
def get(k,x):
 s=M[k];q=(xyz(x)-np.array(s['cameraWorldM']))@np.array(s['rotationWorldToCamera']).T;K=s['intrinsicsNormalized'];return (q[:,:2]/q[:,2:]*K[:2]+K[2:])*np.array(s['imageSize'])
def err(x,ks):
 a=[]
 for k in ks:
  q=get(k,x)
  for i,v in enumerate(obs[k]):
   if v is not None:a.extend(q[i]-v)
 return np.array(a)
def fit(ks):
 return least_squares(lambda x:err(x,ks),[0,-19,19,27,10],bounds=([-8,-30,10,20,3],[8,-10,30,35,16]),loss='soft_l1',f_scale=3,max_nfev=400).x
s=fit(list(obs));e=np.linalg.norm(err(s,list(obs)).reshape(-1,2),axis=1);loo=[]
for k in obs:loo.extend(np.linalg.norm(err(fit([x for x in obs if x!=k]),[k]).reshape(-1,2),axis=1))
report={'cornerPlaneOffsetM':float(s[0]),'alongRangeM':s[1:3].tolist(),'widthM':float(s[2]-s[1]),'heightRangeM':[float(s[4]),float(s[3])],'cornersWorldM':xyz(s).tolist(),'medianFitPx':float(np.median(e)),'medianLeaveOneOutPx':float(np.median(loo)),'p90LeaveOneOutPx':float(np.percentile(loo,90)),'observations':obs,'limits':'Approximate actual masonry/cornice junctions, consistent vertical orientation from window axis fit. No exact back/side-body depth measurement.'}
(p/'main-body-corners-671-private.json').write_text(json.dumps(report,indent=2));print(report)
out=Image.new('RGB',(1000,700),'#222');D=ImageDraw.Draw(out)
for j,k in enumerate(obs):
 im=Image.open(p/f'view-{k}.jpg').convert('RGB');d=ImageDraw.Draw(im);uv=get(k,s)
 for i,u in enumerate(obs[k]):
  if u is None:continue
  v=uv[i];d.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white');d.ellipse((v[0]-3,v[1]-3,v[0]+3,v[1]+3),outline='lime',width=2);d.line((*u,*v),fill='yellow')
 b=(int(uv[:,0].min()-25),int(uv[:,1].min()-25),int(uv[:,0].max()+25),int(uv[:,1].max()+25));im=im.crop(b);im.thumbnail((330,330));X=j%3*333;Y=j//3*350;out.paste(im,(X,Y+20));D.text((X+5,Y+3),f'Actual train {k}',fill='white')
out.save(p/'main-body-corners-671-overlay-private.jpg',quality=94)
