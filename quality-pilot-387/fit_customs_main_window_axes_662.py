"""Fit seven actual tall Customs facade window strips from multiple calibrated
native training panorama crops. Fit shared upright plane, heights and spacing;
no withheld camera used. Some bottom corners occluded and excluded."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/customs-front-661');M={int(q['key'].split('-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']}
r=json.load(open(p.parent/'customs-south-clock-592/lower-shaft-fit-612-private.json'));C0=np.array(r['centerXZ']);a0=r['orientationEastDeg']
# Image-left to right strips all face east. First and last are larger-spacing bays.
obs={
20:[[(630,665),(628,773)],[(664,652),(664,770)],[(685,649),(685,768)],[(710,645),(710,767)],[(735,639),(735,765)],[(760,632),(760,762)],[(798,626),(798,761)]],
45:[(None,None),(None,None),(None,None),(None,None),[(733,632),None],[(770,624),None],[(838,616),(836,780)]],
120:[(None,None),[(639,613),None],[(691,614),None],[(743,617),None],[(791,618),None],[(837,621),None],[(918,625),None]],
170:[[(628,632),(625,772)],[(680,642),(678,773)],[(711,648),(709,777)],[(737,651),None],[(763,657),None],[(789,661),None],(None,None)],
195:[[(659,645),(656,761)],[(694,652),(693,763)],[(717,658),(716,765)],[(738,662),(737,766)],[(758,666),(757,766)],[(775,669),(775,768)],[(809,677),(809,771)]],
220:[(None,None),[(702,659),(701,752)],[(718,663),(717,755)],[(734,667),(733,756)],[(749,672),(748,757)],[(764,674),(764,759)],[(790,680),(790,765)]]}
def xyz(a):
 th=np.deg2rad(a[0]);E=np.array([np.cos(th),np.sin(th)]);N=np.array([np.sin(th),-np.cos(th)]);C=C0+E*a[1];n=a[2]+np.array([-a[3]*2-a[4],-a[3]*2,-a[3],0,a[3],a[3]*2,a[3]*2+a[4]])
 return np.array([[[*(C+N*q)[:1],h,(C+N*q)[1]] for h in a[5:7]] for q in n])
def project(a,k):
 X=xyz(a);q=M[k];R=np.array(q['rotationWorldToCamera']);cam=np.array(q['cameraWorldM']);K=q['intrinsicsNormalized'];P=(X-cam)@R.T;return (P[...,:2]/P[...,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
def err(a,ks):
 V=[]
 for k in ks:
  UV=project(a,k)
  for i,pairs in enumerate(obs[k]):
   for j,v in enumerate(pairs):
    if v is not None:V.extend(UV[i,j]-v)
 return np.array(V)
# Positive N follows image right. Fit with actual camera observations.
lo=[a0-14,4,-10,2,3,15,-3];hi=[a0+14,35,10,8,12,42,15]
def fit(ks):return least_squares(lambda a:err(a,ks),[a0,15,0,5,7,27,7],bounds=(lo,hi),loss='soft_l1',f_scale=3,max_nfev=500).x
a=fit(list(obs));errors=np.linalg.norm(err(a,list(obs)).reshape(-1,2),axis=1);loo=[]
for k in obs:
 aa=fit([j for j in obs if j!=k]);q=np.linalg.norm(err(aa,[k]).reshape(-1,2),axis=1);loo.extend(q)
x=xyz(a);result={'orientationEastDeg':float(a[0]),'eastOffsetFromTowerM':float(a[1]),'alongCenterM':float(a[2]),'internalBaySpacingM':float(a[3]),'outerBaySpacingM':float(a[4]),'topY':float(a[5]),'bottomY':float(a[6]),'windowStripWorldM':x.tolist(),'medianFitPx':float(np.median(errors)),'p90FitPx':float(np.percentile(errors,90)),'medianLeaveOneOutPx':float(np.median(loo)),'p90LeaveOneOutPx':float(np.percentile(loo,90)),'observations':obs,'limits':'Approximate manually chosen opening centerlines and level bounds. Some view points occluded. Verify fit visually; not a dense wall scan.'}
(p/'window-axes-662-private.json').write_text(json.dumps(result,indent=2));print(result)
out=Image.new('RGB',(1000,720),'#333');dr=ImageDraw.Draw(out)
for j,k in enumerate(obs):
 im=Image.open(p/f'view-{k}.jpg').convert('RGB');d=ImageDraw.Draw(im);P=project(a,k)
 for i,q in enumerate(obs[k]):
  for h,u in enumerate(q):
   if u is None:continue
   v=P[i,h];d.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white');d.ellipse((v[0]-3,v[1]-3,v[0]+3,v[1]+3),outline='lime',width=2);d.line((*u,*v),fill='yellow')
 box=(int(P[:,:,0].min()-45),int(P[:,:,1].min()-20),int(P[:,:,0].max()+45),int(P[:,:,1].max()+25));im=im.crop(box);im.thumbnail((330,330));xx=j%3*333;yy=j//3*360;out.paste(im,(xx,yy+20));dr.text((xx+5,yy+3),f'Actual train {k}',fill='white')
out.save(p/'window-axes-662-overlay-private.jpg',quality=94)
