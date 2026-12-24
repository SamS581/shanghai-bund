"""Fit a real central timber/stone bench top rectangle and stone base from
manually identified corresponding corners in five actual TRAIN views.
Train-only fit and leave-one-view-out residual. Independent holdout later.
No people texture sampled, no missing geometry claimed measured."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
root=Path('bench-train-383');out=Path('bench-fit-384');out.mkdir(exist_ok=True);views=json.load(open(root/'views.json'));G=json.load(open('release374/Full-scene/scene-manifest.json'))['pavement']
# 0 rear left, 1 rear right, 2 front right, 3 front left, 4 lower front right, 5 lower front left. Only confidently visible endpoints.
marks={2:{0:[150,638],1:[374,613],2:[377,625],3:[144,650],4:[377,646],5:[148,675]},3:{0:[478,628],1:[661,605],2:[673,614],3:[495,638],4:[673,637],5:[495,661]},4:{0:[628,606],1:[790,589],2:[795,596],3:[646,614],4:[795,615],5:[647,635]},5:{1:[918,582],2:[928,590],3:[794,608],4:[928,610]},6:{0:[862,588],1:[999,571],2:[1004,578],3:[883,595],4:[1004,595],5:[884,612]}}
def ground(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for s in G['planeBands']:
  a,b,c=s['planeYXZ'];lo,hi=s['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def vertices(q):
 x,z,theta,L,W,H=q;u=np.array([-np.sin(theta),-np.cos(theta)]);n=np.array([np.cos(theta),-np.sin(theta)]);p=np.array([x,z]);xz=np.asarray([p-u*L/2-n*W/2,p+u*L/2-n*W/2,p+u*L/2+n*W/2,p-u*L/2+n*W/2]);y=ground(x,z)+H;return np.vstack([np.column_stack([xz[:,0],np.full(4,y),xz[:,1]]),[xz[2,0],ground(*xz[2]),xz[2,1]],[xz[3,0],ground(*xz[3]),xz[3,1]]])
def proj(P,v):
 C=np.array(v['cameraWorldM']);R=np.array(v['RworldToCam']);p=(P-C)@R.T;f=v['focal'];S=v['size'];return p[:,:2]/p[:,2,None]*f+S/2-.5
def fit(ids):
 def residual(q):
  P=vertices(q);r=[]
  for j in ids:
   v=proj(P,views[j]);r.extend((v[list(marks[j])]-np.array(list(marks[j].values()))).ravel())
  return np.array(r)
 return least_squares(residual,[48,230.7,.35,4.2,.65,.46],bounds=([44,225,-.3,2.8,.3,.22],[55,236,1.,5.5,1.5,.8]),loss='soft_l1',f_scale=3,max_nfev=400)
ids=list(marks);q=fit(ids).x;P=vertices(q);res=[];grid=Image.new('RGB',(3*512,2*275),'#171717');draw=ImageDraw.Draw(grid)
for k,j in enumerate(ids):
 pred=proj(P,views[j]);m=marks[j];err=np.linalg.norm(pred[list(m)]-np.array(list(m.values())),axis=1);loo=fit([i for i in ids if i!=j]).x;err2=np.linalg.norm(proj(vertices(loo),views[j])[list(m)]-np.array(list(m.values())),axis=1);res.append({'trainingOrdinal':j,'markedCorners':len(m),'medianFitPx':float(np.median(err)),'medianLeaveOneViewOutPx':float(np.median(err2))});im=Image.open(root/f'bench-train-{j}.jpg');d=ImageDraw.Draw(im)
 for i,(x,y) in enumerate(pred):d.ellipse((x-5,y-5,x+5,y+5),outline='#00ff80',width=3)
 for i,(x,y) in m.items():d.line((x-5,y,x+5,y),fill='#ff6b44',width=2);d.line((x,y-5,x,y+5),fill='#ff6b44',width=2)
 x=k%3*512;y=k//3*275;grid.paste(im.crop((0,420,1024,920)).resize((512,250)),(x,y+24));draw.text((x+4,y+4),f'View {j} fit {np.median(err):.1f}px; leave-out {np.median(err2):.1f}px',fill='white')
report={'lengthM':float(q[3]),'widthM':float(q[4]),'heightM':float(q[5]),'centerXZ':[float(q[0]),float(q[1])],'yawRad':float(q[2]),'trainingViews':len(ids),'trainingMarkedCorners':sum(len(m) for m in marks.values()),'medianFitPx':float(np.median([x['medianFitPx'] for x in res])),'medianLOOPx':float(np.median([x['medianLeaveOneViewOutPx'] for x in res])),'candidateCorners':P.tolist(),'views':res,'limits':'Real manually matched training photo corners; fitted rectangular geometry and actual blended ground, no independently withheld photo used in fit. Stone and timber thickness requires inspection.'};(out/'report.json').write_text(json.dumps(report,indent=2));grid.save(out/'fit-grid.jpg',quality=95);print(report)
