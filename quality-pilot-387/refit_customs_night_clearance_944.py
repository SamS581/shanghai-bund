"""Register two differently lit archive night photographs per side using
actual measured Customs clock, window axes and visible side-strip landmarks.
Hold out 2-3 landmark controls per photo; reserve whole image colors for 2014
north and 2014 south comparisons. Older sources represent historic lighting,
not evidence of exact 2025 lighting."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'customs-night-flank-909';w=json.load(open(p/'customs-front-661/window-axes-662-private.json'))
east=np.array(w['windowStripWorldM'])
north=np.array(json.load(open(p/'customs-side-672/north-side-axes-673-private.json'))['windowWorldM'])
south=np.array(json.load(open(p/'customs-side-672/south-side-strip-675-private.json'))['worldM'])
clockE=np.array(json.load(open(p/'west-landmarks-483-fit.json'))['customsFrontClockCenter']['worldM'])
clockN=np.array(json.load(open(p/'customs-north-clock-598/north-clock-fit-private.json'))['worldM'])
clockS=np.array(json.load(open(p/'customs-south-clock-592/south-clock-fit-private.json'))['worldM'])
flag=json.load(open(p/'customs-south-clock-592/flagpole-fit-625-private.json'));flagbase=np.array([flag['axisXZ'][0],flag['baseY'],flag['axisXZ'][1]])
# Window centers recorded at top dark openings, not projected lamp glow.
rows={
'north-train':{'file':'The Customs House Shanghai Night View.JPG','side':'north','focalPrior':2354,'tops':[[513.5,717],[550,707],[573,700],[595,694],[616,687],[640,679],[674,669]],'clocks':[[682,316],[756,309]],'nearStrip':[750,670],'bottoms':{0:[506,913],6:[668,904]},'flagbase':[741,138]},
'north-reserve':{'file':'2014.11.15.190948 Customs House Bund night Shanghai.jpg','side':'north','focalPrior':3667,'tops':[[321,827],[380,806],[413,797],[445,787],[481,776],[516,765],[572,751]],'clocks':[[550,290],[651,282]],'nearStrip':[681,753],'bottoms':{}},
'south-train':{'file':'2014.11.15.195626 Customs House Bund night Shanghai.jpg','side':'south','focalPrior':1958,'tops':[[384,577],[446,606],[484,621],[518,636],[551,648],[582,660],[639,677]],'clocks':[[456,242],[371,230]],'nearStrip':[282,574],'bottoms':{0:[370,865],6:[635,901]},'flagbase':[413,67]},
'south-reserve':{'file':'2014.11.15.192034 HSBC Building Customs House Bund night Shanghai.jpg','side':'south','focalPrior':2875,'tops':[[1077,724],[1117,734],[1140,741],[1167,746],[1191,751],[1216,757],[1250,768]],'clocks':[[1092,430],[1030,429]],'nearStrip':[1010,719],'bottoms':{},'flagbase':[1049,282]}}
# 195626 two clock positions: broad east dial left, narrow south right.
# East window strip order matches south-to-north in both views.
for key,q in list(rows.items()):
 if "reserve" not in key:continue
 n=q['side']=='north';X=list(east[:,0])+[clockE,clockN if n else clockS,north[0,0] if n else south[0]]
 U=q['tops']+q['clocks']+[q['nearStrip']];labels=[f'front-top-{i}' for i in range(7)]+['east-clock','side-clock','nearest-side-strip-top']
 for i,uv in q['bottoms'].items():X.append(east[i,1]);U.append(uv);labels.append(f'front-bottom-{i}')
 if 'flagbase' in q:X.append(flagbase);U.append(q['flagbase']);labels.append('flagbase')
 X=np.array(X);U=np.array(U);f0=q['focalPrior'];reserve=np.array([1,3,5]) if key=="south-train" else np.array([1,5,9]);train=np.ones(len(X),bool);train[reserve]=False
 def proj(a,Y=X):
  C=a[:3];yaw,pitch,roll=np.deg2rad(a[3:6]);fw=np.array([np.cos(yaw)*np.cos(pitch),np.sin(pitch),np.sin(yaw)*np.cos(pitch)]);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(fw,right);R=np.stack([right*np.cos(roll)+down*np.sin(roll),-right*np.sin(roll)+down*np.cos(roll),fw]);Z=(Y-C)@R.T;return Z[:,:2]/np.maximum(Z[:,2:],.2)*a[6]+[750,500],R
 low=[-30,-.45 if n else -1.75,-280 if n else 140,100 if n else 180,-15,-12,f0*.78];high=[155,1.5,90 if n else 420,180 if n else 265,45,12,f0*1.22]
 def err(a):return np.r_[(proj(a)[0][train]-U[train]).ravel(),.003*(a[6]-f0),1.5*(a[1]-(-.3 if n else -1.4))]
 sol=[]
 for xx in [15,45,75,100]:
  for zz in ([-140,-80,-20,40] if n else [185,230,275,340]):
   yaw=np.rad2deg(np.arctan2(113-zz,-50-xx))%360;init=[xx,1,zz,np.clip(yaw,low[3]+.1,high[3]-.1),10,0,f0]
   try:sol.append(least_squares(err,init,bounds=(low,high),loss='soft_l1',f_scale=4,max_nfev=600))
   except ValueError:pass
 a=min(sol,key=lambda x:x.cost).x;pred,R=proj(a);e=np.linalg.norm(pred-U,axis=1)
 q.update({'C':a[:3].tolist(),'R':R.tolist(),'focalPx':float(a[6]),'dimensions':[1500,1000],'controlLabels':labels,'observationsPx':U.tolist(),'projectedPx':pred.tolist(),'trainingMedianPx':float(np.median(e[train])),'reservedMedianPx':float(np.median(e[reserve])),'reservedMaxPx':float(max(e[reserve])),'errorsPx':e.tolist(),'reservedControls':reserve.tolist(),'role':'whole-photo color reserve' if 'reserve' in key else 'training colors only','accepted':bool(np.median(e[train])<9 and np.median(e[reserve])<14 and np.max(e[train])<20 and np.max(e[reserve])<18)})
 print(key,q['C'],q['focalPx'],q['trainingMedianPx'],q['reservedMedianPx'],q['errorsPx'],flush=True)
 im=Image.open(d/q['file']).convert('RGB').resize((1500,1000));dr=ImageDraw.Draw(im)
 for i,(u,v) in enumerate(zip(U,pred)):
  dr.ellipse((u[0]-4,u[1]-4,u[0]+4,u[1]+4),outline='white',width=2);dr.ellipse((v[0]-5,v[1]-5,v[0]+5,v[1]+5),outline='lime' if train[i] else 'magenta',width=2);dr.line((*u,*v),fill='white');dr.text((u[0]+5,u[1]-10),labels[i],fill='white',stroke_width=1,stroke_fill='black')
 im.save(d/(key+'-registration-944.jpg'),quality=94)
(d/'camera-944-private.json').write_text(json.dumps({k:q for k,q in rows.items() if 'reserve' in k},indent=2));(d/'registration-944-public.json').write_text(json.dumps({k:{j:q[j] for j in ['side','role','trainingMedianPx','reservedMedianPx','reservedMaxPx','accepted']} for k,q in rows.items() if 'reserve' in k},indent=2))
