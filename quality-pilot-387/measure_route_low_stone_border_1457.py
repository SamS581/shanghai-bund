"""Full-route TRAIN-only low masonry edge measurement. Estimate
camera-balanced lateral position / vertical profile from cross-supported
static masonry depth returns near mapped western border. Independent
TRAIN-role geometry reserves, not whole-photo appearance fit. Keep
already fitted central stone seat and uncertain ends untouched.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');o=p/'route-stone-border-1457';o.mkdir(exist_ok=True);M=json.load(open('release382/Full-scene/scene-manifest.json'));G=M['pavement'];E=np.asarray(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);B=M['westBorder']['nodes'];bz=np.array([q['zM']for q in B]);bo=np.array([q['smoothOffsetM']for q in B]);bh=np.array([q['smoothTopHeightM']for q in B]);Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);P=[];C=[];L=[];O=[]
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def border(z):return np.interp(z,E[:,0],E[:,1])+np.interp(z,bz,bo)
for i,q in enumerate(Q):
 sid=q['id'];D=np.load(Path('capture/depth')/(sid+'.npz'));h,w=D['shape'];v,u=np.divmod(D['index'],w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;lab=np.asarray(Image.open(Path('capture/train')/(sid+'-labels.png')));l=lab[np.clip(((v+.5)/h*lab.shape[0]).astype(int),0,lab.shape[0]-1),np.clip(((u+.5)/w*lab.shape[1]).astype(int),0,lab.shape[1]-1)];sel=(D['agree']>=2)&(D['depth']<23)&np.isin(l,[3,4]);dep=D['depth'][sel];ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1)[sel];X=ray@np.array(q['rotationCameraToWorld']).T*dep[:,None]+q['cameraLocalM'];x,y,z=X.T;off=x-border(z);rel=y-gy(x,z);ok=(off>-2.25)&(off<1.6)&(rel>.045)&(rel<1.0)&(z>E[0,0]+4)&(z<E[-1,0]-4)&(q['cameraLocalM'][0]-x>1.0)
 if ok.any():P.append(X[ok].astype('f4'));C.append(np.full(ok.sum(),i,'i2'));L.append(l[sel][ok]);O.append(np.c_[off[ok],rel[ok]].astype('f4'))
 if i%36==0:print('1457 camera',i,sum(len(x)for x in P),flush=True)
P=np.concatenate(P);C=np.concatenate(C);L=np.concatenate(L);O=np.concatenate(O);print('source static low masonry',len(P),flush=True);rows=[];train=C%4!=1;reserve=~train;zmin=max(E[0,0]+5,bz.min()+5);zmax=min(E[-1,0]-5,bz.max()-5);centers=np.arange(np.ceil(zmin/8)*8+4,zmax-4,8)
for z in centers:
 lo,hi=z-4,z+4;inside=(P[:,2]>=lo)&(P[:,2]<hi);fit=inside&train;test=inside&reserve;protected=bool(hi>=-11 and lo<=77)
 # Candidate lateral mode from camera-balanced feature supports, with
 # each camera contributing at most one vote per narrow metric bin.
 bins=np.arange(-2.20,1.61,.12);fc=np.unique(C[fit]);rc=np.unique(C[test]);r={'rangeM':[float(lo),float(hi)],'fitCameras':len(fc),'reserveCameras':len(rc),'fitPoints':int(fit.sum()),'reservePoints':int(test.sum()),'protectedExistingCentralSeat':protected,'qualified':False}
 if protected or len(fc)<3 or len(rc)<2 or fit.sum()<35 or test.sum()<15:rows.append(r);continue
 votes=np.zeros(len(bins));spread=np.zeros(len(bins))
 for c in fc:
  xx=O[fit&(C==c),0];votes+=np.array([(abs(xx-x)<.17).sum()>=3 for x in bins]);spread+=np.array([(abs(xx-x)<.17).mean() for x in bins])
 score=votes+.5*spread-.05*abs(bins);mode=float(bins[score.argmax()]);near=fit&(abs(O[:,0]-mode)<.28);fn=np.unique(C[near]);rn=np.unique(C[test&(abs(O[:,0]-mode)<.30)])
 if len(fn)<3 or len(rn)<2:rows.append(r);continue
 # Estimate front using median of the nearby camera point medians,
 # not the entire broad prior hedge volume. Height is a bounded upper
 # percentile of supported returns, not a precise coping top.
 fitmed=np.array([np.median(O[near&(C==c),0])for c in fn]);off=float(np.median(fitmed));hvals=np.array([np.quantile(O[near&(C==c),1],.84)for c in fn]);height=float(np.median(hvals));q=test&(abs(O[:,0]-off)<.45);rn=np.unique(C[q])
 off0=np.array([np.median(O[q&(C==c),0])for c in rn]);height0=np.array([np.quantile(O[q&(C==c),1],.84)for c in rn])
 # Source camera reserve evaluates same predeclared candidate window.
 # Also report all-point window coverage against old mapped line to avoid
 # falsely improving on a candidate-selected subset.
 baseline=[];candidate=[];coverage0=[];coverage1=[]
 for c in np.unique(C[test]):
  s=test&(C==c);v=O[s,0];baseline.append(float(np.median(abs(v))));candidate.append(float(np.median(abs(v-off))));coverage0.append(float((abs(v)<.25).mean()));coverage1.append(float((abs(v-off)<.25).mean()))
 err0=float(np.mean(baseline));err1=float(np.mean(candidate));cov0=float(np.mean(coverage0));cov1=float(np.mean(coverage1));span=float(np.ptp(P[near,2]));r.update({'offsetM':off,'estimatedMasonryHeightM':height,'estimatedHeightNotHedgeHeight':True,'fitNearbyCameras':len(fn),'reserveNearbyCameras':len(rn),'fitLongitudinalSpanM':span,'fitMedianCameraXResidualM':float(np.median(abs(fitmed-off))) if fitmed.size else None,'reserveNearbyMedianXResidualM':float(np.median(abs(off0-off))) if len(off0) else None,'reserveNearbyMedianHeightResidualM':float(np.median(abs(height0-height))) if len(height0) else None,'wholePredefinedReserveMeanLateralErrorPriorM':err0,'wholePredefinedReserveMeanLateralErrorCandidateM':err1,'wholePredefinedReserveCoveragePrior':cov0,'wholePredefinedReserveCoverageCandidate':cov1})
 r['qualified']=bool(len(rn)>=2 and span>3.5 and .18<height<.84 and abs(off)<1.5 and len(off0)>1 and np.median(abs(off0-off))<.20 and np.median(abs(height0-height))<.24 and (err1<err0*.87 or cov1>cov0+.15) and cov1>cov0+.03)
 rows.append(r);print('1457 interval',r,flush=True)
qualified=[q for q in rows if q['qualified']];R={'fitCamerasWithPoints':int(len(np.unique(C[train]))),'geometryReserveCamerasWithPoints':int(len(np.unique(C[reserve]))),'lowMasonryStereoSamples':len(P),'testedIntervals':len(rows),'protectedCentralIntervals':sum(q['protectedExistingCentralSeat']for q in rows),'qualifiedIntervals':len(qualified),'qualifiedLengthM':len(qualified)*8,'rows':rows,'limits':'Approximate low masonry lateral mode and upper percentile height near mapped western border. Whole interval independent TRAIN-role geometry reserve evaluated; no whole-photo appearance fit. May be wall/seat/curb, not exact identity, coping width, or full structure. Actual active geometry audit and photo overlays required before changes.'};(o/'border-1457-public.json').write_text(json.dumps(R,indent=2,default=lambda x:x.item()));np.savez_compressed(o/'low-masonry-1457-private.npz',positions=P,relative=O,cameraOrdinal=C,label=L)
im=Image.new('RGB',(1480,520),'#232629');g=ImageDraw.Draw(im);g.text((8,6),'Measured native low masonry returns relative to mapped western planted border, fit/geometry reserve',fill='white')
def px(z):return 35+(z-zmin)/(zmax-zmin)*1410
for z in np.arange(-200,301,50):
 if zmin<=z<=zmax:g.line((px(z),40,px(z),490),fill='#424952');g.text((px(z)-12,494),str(z)+'m',fill='white')
for i in range(0,len(P),4):
 z=P[i,2];y=O[i,0]
 if zmin<z<zmax:g.point((px(z),140-y*48),fill='#649cc7' if train[i] else '#bfc7d0')
for q in rows:
 a,b=q['rangeM'];col='#54c88e' if q['qualified']else '#81858a'
 if 'offsetM'in q:
  h=140-q['offsetM']*48;g.line((px(a),h,px(b),h),fill=col,width=3);hh=420-q['estimatedMasonryHeightM']*170;g.line((px(a),hh,px(b),hh),fill=col,width=4)
 if q['protectedExistingCentralSeat']:g.rectangle((px(a),458,px(b),476),fill='#8f631e')
for y,label in [(140,'prior border line; lateral return modes'),(420,'estimated height of supported masonry above pavement')]:g.line((35,y,1445,y),fill='#b6b6b6');g.text((36,y-19),label,fill='white')
im.save(o/'border-1457-private.jpg',quality=93);print({k:v for k,v in R.items()if k!='rows'},flush=True)
