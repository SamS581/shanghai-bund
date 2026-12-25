"""Actual public pedestrian ground appearance at recalibrated 1140 cameras.
Conservative manual ground-only polygons and explicit moving-person/rail
exclusions on six training photos. Map onto measured existing pavement
plane, not a single image pasted onto screen; two stations about 9m apart.
Fit small source-plane registration from static SIFT correspondences, with
held-out feature checks, before cross-station color agreement. Unknown
areas remain transparent. No reserve source colors used.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104';out=p/'public-day-ground-1146';out.mkdir(exist_ok=True)
poses=json.load(open(p/'day-train-pose-1140/source-poses-1140-private.json'));M=json.load(open('release382/Full-scene/scene-manifest.json'))
# Coordinates on 512x384 inspection photographs; intentionally exclude the
# distant plaza/horizon and moving people. Enlarged exclusions avoid faces.
rois={
0:[(0,236),(145,212),(220,206),(290,206),(350,212),(512,230),(512,384),(0,384)],
1:[(0,229),(70,216),(150,204),(240,207),(320,212),(512,225),(512,384),(0,384)],
2:[(0,227),(85,211),(142,204),(225,209),(310,213),(512,225),(512,384),(0,384)],
3:[(0,223),(90,207),(145,208),(225,220),(291,236),(332,262),(512,289),(512,384),(0,384)],
4:[(0,223),(90,212),(160,209),(235,222),(311,240),(358,266),(512,286),(512,384),(0,384)],
5:[(0,232),(100,223),(175,219),(260,227),(330,244),(385,285),(512,302),(512,384),(0,384)]}
people={
0:[(137,195,167,245),(173,191,201,257),(208,195,236,254),(237,191,262,251),(256,194,286,242),(301,194,331,230),(351,193,383,233),(390,186,437,233),(437,188,461,230)],
1:[(57,192,89,246),(95,188,136,258),(142,196,171,256),(175,190,206,255),(202,190,238,243),(248,187,286,232),(315,187,342,231),(345,189,375,230)],
2:[(8,191,43,247),(54,187,95,260),(97,191,132,266),(145,190,174,256),(165,191,211,244),(214,185,250,231),(278,186,297,230),(307,187,350,230),(459,180,503,237)],
3:[(0,187,46,309),(86,191,124,262),(137,195,162,269),(160,194,190,270),(221,194,251,263),(264,194,283,245)],
4:[(0,192,31,262),(31,190,78,310),(116,196,145,262),(165,195,192,270),(189,194,216,270),(247,194,277,267),(285,194,305,247)],
5:[(51,192,120,324),(159,201,190,268),(208,203,237,282),(228,201,264,283),(289,200,326,278),(341,204,360,265)]}
step=.035;x0=7.;z0=74.;W=840;H=1400;xx=x0+(np.arange(W)+.5)*step;zz=z0+(np.arange(H)+.5)*step;X,Z=np.meshgrid(xx,zz);a,b,c=M['pavement']['planeYXZ'];Y=a*X+b*Z+c
for q in M['pavement']['planeBands']:
 a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((Z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);Y=Y*(1-t)+(a*X+b*Z+c)*t
P=np.stack([X,Y,Z],-1);V=[];proof=Image.new('RGB',(3*320,2*270),'#222');dr=ImageDraw.Draw(proof)
for k in range(6):
 q=poses[str(k)];C=np.asarray(q['C']);R=np.asarray(q['R']);im=Image.open(d/f'north-day-{k}.png-private.bin').convert('RGB');w,h=im.size;rgb=np.asarray(im);mask=Image.new('L',(512,384));D=ImageDraw.Draw(mask);D.polygon(rois[k],fill=255)
 for box in people[k]:D.rectangle(box,fill=0)
 mask=np.asarray(mask.resize((w,h),Image.Resampling.NEAREST));mask=cv2.erode(mask,np.ones((7,7),'u1'))
 r=(P-C)@R.T;depth=r[...,2];fx,fy,cx,cy=np.array(q['Knormalized'])*[w,h,w,h];u=(fx*r[...,0]/np.maximum(depth,.05)+cx).astype('f4')-.5;v=(fy*r[...,1]/np.maximum(depth,.05)+cy).astype('f4')-.5
 color=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);a=cv2.remap(mask,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0;duz,dux=np.gradient(u);dvz,dvx=np.gradient(v);# Smallest singular value of native projection per ortho cell (conservative).
 trace=dux**2+duz**2+dvx**2+dvz**2;det=(dux*dvz-duz*dvx)**2;smin=np.sqrt(np.maximum((trace-np.sqrt(np.maximum(trace**2-4*det,0)))/2,0))
 good=a&(depth>1.2)&(depth<25)&(smin>.18);color=np.where(good[...,None],color,0).astype('u1')
 V.append({'k':k,'group':k//3,'rgb':color,'ok':good,'nativeSample':np.where(good,smin,0).astype('f4')})
 orig=Image.fromarray(np.where((mask>0)[...,None],rgb,0));orig.thumbnail((320,240));proof.paste(orig,(k%3*320,k//3*270));dr.text((k%3*320+3,k//3*270+244),f'Train {k} static mask',fill='white')
 print('source',k,'ground cells',int(good.sum()),flush=True)
proof.save(out/'source-ground-masks-1146-private.jpg',quality=93)
# Ground-plane source alignment: compare static orthorectified source patches.
# Use one reference in each capture station, then bridge the groups. Match
# SIFT features with ratio+mutual check; split matched features prospectively.
sift=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.008,edgeThreshold=14)
for q in V:
 gray=cv2.cvtColor(q['rgb'],cv2.COLOR_RGB2GRAY);gray=cv2.createCLAHE(2.,(12,16)).apply(gray);mask=cv2.erode(q['ok'].astype('u1')*255,np.ones((9,9),'u1'));q['kp'],q['desc']=sift.detectAndCompute(gray,mask);print('features',q['k'],len(q['kp']),flush=True)
bf=cv2.BFMatcher(cv2.NORM_L2)
def fit(q,t):
 if q['desc'] is None or t['desc'] is None:return None
 m1=bf.knnMatch(q['desc'],t['desc'],k=2);m2=bf.knnMatch(t['desc'],q['desc'],k=2);rev={a.queryIdx:a.trainIdx for z in m2 if len(z)==2 for a,b in [z] if a.distance<.78*b.distance}
 pairs=[(a.queryIdx,a.trainIdx) for z in m1 if len(z)==2 for a,b in [z] if a.distance<.78*b.distance and rev.get(a.trainIdx)==a.queryIdx]
 if len(pairs)<18:return None
 x=np.array([q['kp'][i].pt for i,j in pairs],'f4');y=np.array([t['kp'][j].pt for i,j in pairs],'f4');rng=np.random.default_rng(1146+q['k']*19+t['k']);train=rng.random(len(x))<.78
 if train.sum()<12 or (~train).sum()<5:return None
 A,inl=cv2.estimateAffinePartial2D(x[train],y[train],method=cv2.RANSAC,ransacReprojThreshold=3.5,maxIters=4000,confidence=.999,refineIters=20)
 if A is None:return None
 old=np.linalg.norm(x-y,axis=1);new=np.linalg.norm(x@A[:,:2].T+A[:,2]-y,axis=1);ss=np.linalg.norm(A[:2,0]);angle=np.degrees(np.arctan2(A[1,0],A[0,0]));cent=x.mean(0);shift=np.linalg.norm(A[:,:2]@cent+A[:,2]-cent)*step
 reserve=~train;good=bool(inl.sum()>=12 and np.median(new[reserve])<np.median(old[reserve]) and np.median(new[reserve])<7 and .86<ss<1.14 and abs(angle)<7 and shift<1.8)
 return {'from':q['k'],'to':t['k'],'matches':len(x),'trainInliers':int(inl.sum()),'reserveMatches':int(reserve.sum()),'reserveMedianBeforeCm':float(np.median(old[reserve])*step*100),'reserveMedianAfterCm':float(np.median(new[reserve])*step*100),'scale':float(ss),'rotationDeg':float(angle),'shiftMAtMatchedCenter':float(shift),'qualified':good,'A':A.tolist()}
# Pairwise audit and select maximum-inlier qualified spanning tree to
# reference 0. Any unconnected source is excluded rather than warped freely.
edges=[]
for q in V:
 for t in V:
  if q['k']<=t['k']:continue
  f=fit(q,t)
  if f:edges.append(f)
trans={0:np.eye(3)};selected=[]
while True:
 cand=[]
 for e in edges:
  if not e['qualified']:continue
  i,j=e['from'],e['to'];A=np.vstack([np.array(e['A']),[0,0,1]])
  if i not in trans and j in trans:cand.append((e['trainInliers'],i,trans[j]@A,e))
  elif j not in trans and i in trans:cand.append((e['trainInliers'],j,trans[i]@np.linalg.inv(A),e))
 if not cand:break
 _,k,A,e=max(cand,key=lambda x:x[0]);trans[k]=A;selected.append(e)
print('qualified tree',[(e['from'],e['to'],e['trainInliers'],round(e['reserveMedianAfterCm'],1)) for e in selected],flush=True)
for q in V:
 k=q['k'];fname=out/f'ortho-{k}-private.png';Image.fromarray(np.dstack([q['rgb'],q['ok']*255]).astype('u1')).save(fname)
 if k not in trans:continue
 A=trans[k][:2];q['alignedRGB']=cv2.warpAffine(q['rgb'],A,(W,H),flags=cv2.INTER_LINEAR);q['alignedOK']=cv2.warpAffine(q['ok'].astype('u1'),A,(W,H),flags=cv2.INTER_NEAREST)>0;q['alignedSample']=cv2.warpAffine(q['nativeSample'],A,(W,H),flags=cv2.INTER_LINEAR)
Q=[q for q in V if q['k'] in trans];group0=[q for q in Q if q['group']==0];group1=[q for q in Q if q['group']==1]
def group(qs):
 if not qs:return np.zeros((H,W,3),'f4'),np.zeros((H,W),'f4')
 rgb=np.stack([q['alignedRGB']/255 for q in qs]).astype('f4');a=np.stack([q['alignedOK'] for q in qs]);wt=np.stack([np.clip(q['alignedSample'],.18,2.)*q['alignedOK'] for q in qs]);s=wt.sum(0);i=wt.argmax(0);best=np.take_along_axis(rgb,i[None,...,None],axis=0)[0];# select most resolved sample, no multi-view blur
 return best,s
A,a=group(group0);B,b=group(group1);e=abs(A-B).mean(-1);both=(a>0)&(b>0);ok=both&(e<.095);rgb=np.where((a>=b)[...,None],A,B);alpha=np.uint8(np.where(ok,255,0));texture=np.dstack([np.uint8(np.clip(rgb*255+.5,0,255)),alpha]);texture[~ok]=0
Image.fromarray(texture).save(out/'observed-day-ground-1146-private.png')
comp=Image.new('RGB',(3*340,590),'#222');dr=ImageDraw.Draw(comp)
for j,(label,rgb0,mask) in enumerate([('Station A aligned',A,a>0),('Station B aligned',B,b>0),('Cross-station consistent',rgb,ok)]):
 im=Image.fromarray(np.uint8(np.where(mask[...,None],rgb0*255,0)));im.thumbnail((340,565));comp.paste(im,(j*340,0));dr.text((j*340+4,570),label,fill='white')
comp.save(out/'ground-1146-comparison-private.jpg',quality=95)
report={'gridM':step,'boundsXZ':[x0,z0,x0+W*step,z0+H*step],'shape':[H,W],'sources':6,'connectedSources':sorted(trans),'qualifiedEdges':selected,'allPairwiseFits':edges,'crossStationOverlapM2':float(both.sum()*step**2),'corroboratedColorAreaM2':float(ok.sum()*step**2),'overlapRGBMAE':float(e[both].mean()) if both.any() else None,'corroboratedRGBMAE':float(e[ok].mean()) if ok.any() else None,'limits':'Training public daytime photo masks manually exclude moving people/rail. Actual orthorectification on independently modeled pavement plane; bounded 2D similarity registrations from static features, reserved feature check from same source pairs. No ground source reserve colors. Cross-station intersection only; no fill, no physical albedo/radiance claim; exact pavement geometry and texture registration still candidate. Actual separately registered source/translated view tests needed.'}
(out/'report-1146-public.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ('allPairwiseFits','qualifiedEdges')},flush=True)
