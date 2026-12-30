"""Train-only visible geometry of two static street-side fixture shapes.
No operating systems, readable sign content, light power, or base inference.
"""
import json,zipfile,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import label,binary_closing
from scipy.optimize import least_squares
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=json.load(open('CP1373-west-near-source-camera-private.json'));f=np.array(C['forward']);r=np.array(C['right']);u=np.array(C['up']);W=C['width'];H=C['height'];F=C['focal']
RED={86:290,87:255,88:205,89:164,90:129,91:89};POST={87:862,88:708,89:536,90:421,91:306};HOLD=[79,85,92,95,99]
assert all(P[i]['role']=='train'for i in set(RED)|set(POST))and all(P[i]['role']=='holdout'for i in HOLD)
Q=dict(minTrainViews=5,maxTrainMedianPx=2.5,maxTrainP90Px=5.0,maxHeldMedianPx=3.5,maxHeldP90Px=6.5,minHeldViews=3,maxFixtureDistanceM=30.,maxVisibleRedVerticalAxisDriftM=.20,maxPostPanelAxisDriftM=.30,minRedVisibleHeightM=.6,maxRedVisibleHeightM=2.5,minPostPanelSeparationM=.2,maxPostPanelSeparationM=1.8)
def comp(a,x0,x1,y0,y1,kind):
 z=a[y0:y1,x0:x1];R=z[:,:,0];G=z[:,:,1];B0=z[:,:,2]
 if kind=='red':m=(R>.32)&(R>1.30*G)&(R>1.18*B0)
 else:m=(z.mean(2)>.55)&(np.ptp(z,axis=2)<.29)
 m=binary_closing(m,iterations=1);lab,n=label(m)
 if not n:return None
 best=None
 for k in range(1,n+1):
  yy,xx=np.where(lab==k)
  if len(xx)<5:continue
  height=np.ptp(yy)+1;width=np.ptp(xx)+1
  if kind=='red'and (height<18 or height/width<1.6):continue
  if kind=='white'and (height<3 or height>24 or width>18):continue
  score=len(xx)
  if best is None or score>best[0]:best=(score,yy,xx)
 if best is None:return None
 _,yy,xx=best
 if kind=='red':
  lo=np.quantile(yy,.08);hi=np.quantile(yy,.92);a=xx[yy<=lo+4];b=xx[yy>=hi-4]
  return dict(top=[x0+float(np.median(a)),y0+float(lo)],bottom=[x0+float(np.median(b)),y0+float(hi)],bboxPx=[float(np.ptp(xx)+1),float(hi-lo)])
 return [x0+float(np.mean(xx)),y0+float(np.mean(yy))]
marks={};proof=Image.new('RGB',(3*500,2*350));paint=ImageDraw.Draw(proof)
for k,i in enumerate(RED):
 im=Image.open(f'CP1373-west-train-{i}-private.png').convert('RGB');a=np.asarray(im,dtype=np.float32)/255;out={};draw=ImageDraw.Draw(im)
 x=RED[i];z=comp(a,x-22,x+22,236,302,'red')
 if z:
  out['red-top']=z['top'];out['red-bottom']=z['bottom'];out['redVisibleBBoxPx']=z['bboxPx']
 if i in POST:
  x=POST[i];upper=comp(a,x-24,x+24,147,177,'white');middle=comp(a,x-24,x+24,175,199,'white')
  if upper:out['post-upper']=upper
  if middle:out['post-middle']=middle
 for n,v in out.items():
  if 'BBox' in n:continue
  x,y=v;draw.ellipse((x-3,y-3,x+3,y+3),outline='lime',width=2)
 marks[str(i)]=out;xx=k%3*500;yy=k//3*350;proof.paste(im.resize((500,325)),(xx,yy+20));paint.text((xx+8,yy+3),f'{i} TRAIN',fill='white')
proof.save('CP1374-fixture-train-marks-private.jpg',quality=95)
def cam(i):return B@np.asarray(P[i]['cameraLocalM'])
def direction(p):
 x,y=p;d=f+(x+.5-W/2)/F*r+(H/2-y-.5)/F*u;return d/np.linalg.norm(d)
def project(p,i):
 d=np.asarray(p)-cam(i);z=d@f;return np.array([W/2-.5+F*(d@r)/z,H/2-.5-F*(d@u)/z])
fits={}
for n in ['red-top','red-bottom','post-upper','post-middle']:
 obs=[(int(i),m[n])for i,m in marks.items()if n in m];A=[];D=[]
 if len(obs)<Q['minTrainViews']:fits[n]=dict(visibleTrainViews=len(obs),passTrain=False,reason='insufficient visible');continue
 for i,p in obs:
  v=direction(p);a=np.eye(3)-np.outer(v,v);A.append(a);D.append(a@cam(i))
 p0=np.linalg.lstsq(np.vstack(A),np.concatenate(D),rcond=None)[0];res=lambda p:np.concatenate([project(p,i)-v for i,v in obs]);fit=least_squares(res,p0,loss='soft_l1',f_scale=2);e=np.linalg.norm(res(fit.x).reshape(-1,2),axis=-1);ds=[float(np.linalg.norm(fit.x-cam(i)))for i,v in obs];fits[n]=dict(pointWorld=fit.x.tolist(),visibleTrainViews=len(obs),medianPx=float(np.median(e)),p90Px=float(np.quantile(e,.9)),distanceRangeM=[min(ds),max(ds)],passTrain=bool(np.median(e)<=Q['maxTrainMedianPx']and np.quantile(e,.9)<=Q['maxTrainP90Px']and max(ds)<=Q['maxFixtureDistanceM']),observations=[dict(row=i,mark=v,projection=project(fit.x,i).tolist(),errorPx=float(err))for(i,v),err in zip(obs,e)])
pairs={}
for n,a,b in [('red','red-top','red-bottom'),('post','post-upper','post-middle')]:
 if not(fits[a]['passTrain']and fits[b]['passTrain']):pairs[n]=dict(passTrain=False,reason='individual fit gate');continue
 p=np.array(fits[a]['pointWorld']);q=np.array(fits[b]['pointWorld']);drift=float(np.linalg.norm((p-q)[:2]));h=float(p[2]-q[2]);ok=drift<=Q['maxVisibleRedVerticalAxisDriftM'if n=='red'else'maxPostPanelAxisDriftM']and (Q['minRedVisibleHeightM']<=h<=Q['maxRedVisibleHeightM']if n=='red'else Q['minPostPanelSeparationM']<=h<=Q['maxPostPanelSeparationM'])
 pairs[n]=dict(horizontalAxisDriftM=drift,visibleVerticalSeparationM=h,passTrain=bool(ok))
out=dict(rules=Q,heldRows=HOLD,trainingMarks=marks,landmarkFits=fits,pairs=pairs,limits='Observed visible colored rectangular fixture landmarks, not full mounting, functional system, signage text, illumination or base. Native identity/ground still required.')
Path('CP1374-west-fixture-training-fit-private.json').write_text(json.dumps(out,indent=2));print('fits',[(n,q['visibleTrainViews'],q.get('medianPx'),q.get('p90Px'),q['passTrain'])for n,q in fits.items()]);print('pairs',pairs)
