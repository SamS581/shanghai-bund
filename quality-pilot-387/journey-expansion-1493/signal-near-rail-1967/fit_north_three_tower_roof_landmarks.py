"""Training-only source landmark fitting for the repeated north three-tower group.
No held source used to choose target correspondences or tune geometry.
Source camera calibration retained exactly.
"""
import json,zipfile,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_closing,label
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=json.load(open('magnolia-face11-prior-q79-actual-audit-private.json'))['camera'];ROT=Rotation.from_euler('xyz',C['rotation']);W,H=800,640;F=W*C['lens']/36
# Bounded training-only coarse roof search windows. Same distinct short/left/right
# objects in all rows; exclude lower lamp-occluded portions.
REG={
64:[(620,663,337,365),(663,713,295,325),(714,762,300,330)],
68:[(624,669,338,365),(669,720,295,325),(719,768,300,330)],
74:[(627,672,335,362),(674,720,292,324),(722,771,299,327)],
80:[(632,674,335,365),(677,727,292,326),(728,776,299,328)],
84:[(635,681,336,365),(681,731,292,326),(731,781,298,328)],
88:[(638,686,336,365),(685,735,292,326),(735,784,298,330)],
96:[(647,695,334,364),(694,743,291,325),(744,792,298,329)],
100:[(650,699,334,364),(699,748,291,325),(749,797,298,329)],
104:[(654,703,334,364),(703,752,291,325),(750,799,298,329)]}
HOLD=[53,61,72,85,92,99,107,114];assert all(P[i]['role']=='train' for i in REG) and all(P[i]['role']=='holdout' for i in HOLD)
RULE=dict(heldRows=HOLD,minTrainVisibleViews=6,maxTrainMedianPx=2.5,maxTrainP90Px=5,minimumHeldVisibleViews=4,maxHeldMedianPx=4,maxHeldP90Px=8,minPositiveDepthM=100,maxDepthM=5000,sourceOnly=True,noFitToHeld=True)
def detect(im,r):
 x0,x1,y0,y1=r;block=im[y0:y1,x0:x1];sky=np.median(im[max(0,y0-14):y0-3,x0:x1].reshape(-1,3),axis=0)
 # Sky difference; threshold fixed before triangulation.
 m=np.mean(sky-block,axis=-1)>.065;m=binary_closing(m,iterations=1);lab,n=label(m)
 if n<1:return None
 counts=np.bincount(lab.ravel());counts[0]=0;ident=np.argmax(counts);yy,xx=np.where(lab==ident)
 if len(xx)<70:return None
 top=float(np.quantile(yy,.06));band=yy<=top+9
 if band.sum()<20:return None
 left=float(np.quantile(xx[band],.04));right=float(np.quantile(xx[band],.96))
 if right-left<16:return None
 # Roof line height at left and right quarter bands separately, robust upper quantile.
 lband=(xx>=left)&(xx<=left+(right-left)*.25);rband=(xx>=right-(right-left)*.25)&(xx<=right)
 yL=float(np.quantile(yy[lband],.03));yR=float(np.quantile(yy[rband],.03))
 return [[x0+left,y0+yL],[x0+right,y0+yR]]
def cam(i):return B@np.asarray(P[i]['cameraLocalM'])
def direction(p):
 x,y=p;d=ROT.apply(np.array([(x+.5-W/2)/F,(H/2-y-.5)/F,-1.]));return d/np.linalg.norm(d)
def project(p,i):
 a=ROT.inv().apply(np.asarray(p)-cam(i));return np.array([W/2-.5+F*a[0]/-a[2],H/2-.5-F*a[1]/-a[2]])
marks={};contact=Image.new('RGB',(3*400,3*340));d=ImageDraw.Draw(contact)
for k,(i,regs) in enumerate(REG.items()):
 im=Image.open(f'CP1370-source-train-{i}-north-context-private.png').convert('RGB');a=np.asarray(im,dtype=np.float32)/255;S={};draw=ImageDraw.Draw(im)
 for n,r in zip(['short','left','right'],regs):
  p=detect(a,r)
  if p is None:continue
  S[n]=p
  for x,y in p:draw.ellipse((x-3,y-3,x+3,y+3),outline='lime',width=1)
  draw.rectangle((r[0],r[2],r[1],r[3]),outline='yellow',width=1)
 marks[str(i)]=S;x=k%3*400;y=k//3*340;contact.paste(im.resize((400,320)),(x,y+20));d.text((x+5,y+2),f'{i} TRAIN',fill='white')
contact.save('CP1370-roof-training-marks-private.jpg',quality=95)
out=dict(rule=RULE,trainingRows=list(REG),trainingMarks=marks,fits={})
for n in ['short','left','right']:
 for k in [0,1]:
  obs=[(int(i),v[n][k]) for i,v in marks.items() if n in v]
  A=[];D=[]
  for i,p in obs:
   v=direction(p);a=np.eye(3)-np.outer(v,v);A.append(a);D.append(a@cam(i))
  if len(obs)<RULE['minTrainVisibleViews']:continue
  p0=np.linalg.lstsq(np.vstack(A),np.concatenate(D),rcond=None)[0]
  residual=lambda p:np.concatenate([project(p,i)-v for i,v in obs]);fit=least_squares(residual,p0,loss='soft_l1',f_scale=2)
  errors=np.linalg.norm(residual(fit.x).reshape(-1,2),axis=-1);depths=[float(np.linalg.norm(fit.x-cam(i)))for i,v in obs];out['fits'][f'{n}-{k}']=dict(pointWorld=fit.x.tolist(),trainingViews=len(obs),medianPx=float(np.median(errors)),p90Px=float(np.quantile(errors,.9)),maxPx=float(errors.max()),minDepthM=min(depths),maxDepthM=max(depths),observations=[dict(row=i,mark=v,projected=project(fit.x,i).tolist(),errorPx=float(e))for (i,v),e in zip(obs,errors)],passTrain=bool(np.median(errors)<=RULE['maxTrainMedianPx'] and np.quantile(errors,.9)<=RULE['maxTrainP90Px'] and min(depths)>=RULE['minPositiveDepthM'] and max(depths)<=RULE['maxDepthM']))
out['allTrainPass']=len(out['fits'])==6 and all(q['passTrain']for q in out['fits'].values())
Path('CP1370-north-three-tower-roof-fit-training-private.json').write_text(json.dumps(out,indent=2));print([(n,q['trainingViews'],round(q['medianPx'],2),round(q['p90Px'],2),round(q['minDepthM']),q['passTrain'])for n,q in out['fits'].items()]);print('allTrainPass',out['allTrainPass'])
