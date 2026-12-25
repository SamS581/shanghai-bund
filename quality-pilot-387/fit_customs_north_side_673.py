"""Fit five actual north-side tall window strip axes and the masonry rear
boundary from four native training perspectives. Geometric side plane fit is
not a full back-wall scan; missing vegetation and adjacent overlap excluded."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/customs-side-672');d=p.parent/'customs-front-661';main=json.load(open(d/'main-facade-663-report-private.json'));body=json.load(open(d/'main-body-corners-671-private.json'));C=np.array(main['planeCenterXZ']);a=np.deg2rad(main['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']}
obs={
-10:[[(776,638),(776,758)],[(809,647),(809,760)],[(827,651),(827,761)],(None,None),(None,None)],
5:[[(790,630),(790,760)],[(825,638),(824,761)],[(841,642),(841,764)],[(860,646),(861,765)],(None,None)],
25:[[(817,617),(818,767)],[(850,633),(851,769)],[(869,637),(869,770)],[(887,640),(887,770)],[(918,643),(919,773)]],
45:[[(855,605),(855,774)],[(880,621),(881,777)],[(895,628),(895,780)],[(909,635),(909,781)],[(930,643),(930,783)]]}
# The actual visible rear stone corner in the two clear exposures; upper/lower.
rear={25:[(936,636),(938,776)],45:[(949,640),(949,787)]}
def world(x):
 n=x[0];ee=x[1:6];Y1,Y0=x[6:8];return np.array([[[*(C+N*n+E*e)[:1],y,(C+N*n+E*e)[1]] for y in [Y1,Y0]] for e in ee])
def project(P,k):
 s=M[k];q=(P-np.array(s['cameraWorldM']))@np.array(s['rotationWorldToCamera']).T;K=s['intrinsicsNormalized'];return (q[...,:2]/q[...,2:]*K[:2]+K[2:])*np.array(s['imageSize'])
def residual(x,ks):
 a=[]
 for k in ks:
  q=project(world(x),k)
  for i,vv in enumerate(obs[k]):
   for j,v in enumerate(vv):
    if v is not None:a.extend(q[i,j]-v)
 return np.array(a)
lo=[14,-8,-17,-22,-26,-32,16,4];hi=[26,3,-2,-4,-7,-10,35,17]
def fit(ks):return least_squares(lambda x:residual(x,ks),[19.9,-4,-10,-13,-16,-22,25.3,10.6],bounds=(lo,hi),loss='soft_l1',f_scale=3,max_nfev=500).x
x=fit(list(obs));e=np.linalg.norm(residual(x,list(obs)).reshape(-1,2),axis=1);loo=[]
for k in obs:loo.extend(np.linalg.norm(residual(fit([q for q in obs if q!=k]),[k]).reshape(-1,2),axis=1))
# Independently intersect rear masonry corner pixels on fitted plane.
def inv(k,uv):
 s=M[k];cam=np.array(s['cameraWorldM']);fx,fy,cx,cy=s['intrinsicsNormalized'];W,H=s['imageSize'];u,v=uv;D=np.array([(u/W-cx)/fx,(v/H-cy)/fy,1.])@np.array(s['rotationWorldToCamera']);t=(x[0]-(cam[[0,2]]-C)@N)/(D[[0,2]]@N);P=cam+t*D;return float((P[[0,2]]-C)@E),float(P[1])
rear_est=[inv(k,v) for k,pts in rear.items() for v in pts]
rep={'normalAlongN_M':float(x[0]),'windowEOffsetsM':x[1:6].tolist(),'topY':float(x[6]),'bottomY':float(x[7]),'widthSpacingM':(-np.diff(x[1:6])).tolist(),'medianFitPx':float(np.median(e)),'medianLeaveOneOutPx':float(np.median(loo)),'p90LeaveOneOutPx':float(np.percentile(loo,90)),'rearCornerEstimatesEandY':rear_est,'rearEMedian':float(np.median([v[0] for v in rear_est])),'windowWorldM':world(x).tolist(),'observations':obs,'rearObservations':rear,'limits':'Manually picked tall dark strips, actual static training images only. Side rear edge partially occluded by neighboring building; depth bounded estimate, not a survey.'}
(p/'north-side-axes-673-private.json').write_text(json.dumps(rep,indent=2));print(rep)
out=Image.new('RGB',(1000,700),'#222');D=ImageDraw.Draw(out)
for j,k in enumerate(obs):
 im=Image.open(p/f'view-{k}.jpg').convert('RGB');dr=ImageDraw.Draw(im);P=project(world(x),k)
 for i,v in enumerate(obs[k]):
  for h,u in enumerate(v):
   if u is None:continue
   q=P[i,h];dr.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white');dr.ellipse((q[0]-3,q[1]-3,q[0]+3,q[1]+3),outline='lime',width=2);dr.line((*u,*q),fill='yellow')
 b=(int(P[...,0].min()-30),int(P[...,1].min()-30),int(P[...,0].max()+30),int(P[...,1].max()+30));im=im.crop(b);im.thumbnail((490,320));xx=j%2*500;yy=j//2*350;out.paste(im,(xx,yy+20));D.text((xx+5,yy+3),f'Actual train {k}',fill='white')
out.save(p/'north-side-axes-673-overlay-private.jpg',quality=95)
