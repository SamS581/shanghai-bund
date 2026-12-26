"""Infer real rectangular granite slab orientation and pitches from
direct native image line families. Freeze four entire training-camera
geometry reserves; distinguish metric spacing from absolute grout phase.
No reserve appearance used for candidate fitting, no scene selection."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');d=p/'native-joints-1381';o=d/'rectangle-fit-1382';o.mkdir(exist_ok=True);Q=json.load(open(d/'segments-1381-private.json'));S=json.load(open(d/'segments-1381-public.json'))['rows'];train={'wp/old-00.jpg','wp/old-02.jpg','wp/old-04.jpg','wp/new-01.jpg','wp/new-06.jpg'};names=sorted({q['camera'] for q in Q});reserve=set(names)-train;assert len(reserve)==4
theta=float(np.angle(np.mean([np.exp(4j*np.deg2rad(q['familyDirectionDegModulo90'])) for q in S if q['name'] in train]))/4)
axes=[np.array([np.cos(theta),np.sin(theta)]),np.array([-np.sin(theta),np.cos(theta)])];clusters={}
for name in names:
 for i,n in enumerate(axes):
  pairs=[]
  for q in Q:
   if q['camera']!=name:continue
   P=np.asarray(q['endpointsXZ']);direction=P[1]-P[0];direction/=np.linalg.norm(direction)
   if abs(direction@n)>.12:continue
   pairs.append((float(P.mean(0)@n),q['lengthM']))
  cl=[]
  for x,w in sorted(pairs):
   if cl and x-cl[-1][0][-1]<.075:cl[-1][0].append(x);cl[-1][1].append(w)
   else:cl.append(([x],[w]))
  clusters[(name,i)]=np.array([np.average(a,weights=b) for a,b in cl if sum(b)>.85])
def residual(x,T,phase):return abs((x/T-phase+.5)%1-.5)*T
def fit_1d(x):
 if len(x)<4:return None
 best=[]
 for T in np.linspace(.38,1.60,1221):
  # Use all observed centers as possible phase candidates. Deduplicated
  # line peaks each vote once, not proportional to Hough fragments.
  phases=(x/T)%1;rr=residual(x[:,None],T,phases[None,:]);score=np.sum(np.exp(-(rr/.075)**2),axis=0)
  j=int(np.argmax(score));r=rr[:,j];inside=r<.09;inds=np.rint(x[inside]/T-phases[j]);nu=len(np.unique(inds))
  if nu<3:continue
  missing=max(0,int(inds.max()-inds.min()+1)-nu)
  # Fundamental interval must explain most lines without inserting
  # arbitrary unobserved half-pitch rows.
  merit=score[j]-.28*missing
  best.append((merit,T,phases[j],inside))
 if not best:return None
 _,T,ph,inside=max(best,key=lambda z:z[0]);indices=np.rint(x[inside]/T-ph);A=np.c_[indices,np.ones(len(indices))];pitch,offset=np.linalg.lstsq(A,x[inside],rcond=None)[0]
 if not .38<pitch<1.6:return None
 ph=(offset/pitch)%1;rr=residual(x,pitch,ph);return {'pitchM':float(pitch),'phase':float(ph),'medianLineResidualM':float(np.median(rr)),'inlierFraction':float((rr<.09).mean()),'observedCenters':len(x),'lineCentersM':x.tolist()}
rows=[];summary=[]
for i,n in enumerate(axes):
 fs={name:fit_1d(clusters[name,i]) for name in names};ftrain=[r for name,r in fs.items() if name in train and r and r['inlierFraction']>=.65]
 assert len(ftrain)>=3,(i,fs)
 # Robust training-only pitch consensus. Actual slab dimensions do not
 # change by source pose. Test all other cameras independently.
 T=float(np.median([r['pitchM'] for r in ftrain]));allx=np.concatenate([clusters[name,i] for name in train]);phasegrid=np.linspace(0,1,1001,endpoint=False);score=sum(np.mean(np.exp(-(residual(clusters[name,i][:,None],T,phasegrid[None,:])/.085)**2),0) for name in train);phase=float(phasegrid[np.argmax(score)])
 for name in names:
  x=clusters[name,i];r=fs[name];fixed=residual(x,T,phase);offsetphase=phasegrid[np.argmin(np.median(residual(x[:,None],T,phasegrid[None,:]),axis=0))];rel=residual(x,T,offsetphase)
  rows.append({'axis':i,'name':name,'role':'fit' if name in train else 'geometry-reserve','independentFit':r,'fixedWorldPhaseMedianM':float(np.median(fixed)),'samePitchBestPhaseMedianM':float(np.median(rel)),'pitchRelativeDeviationPct':float(100*(r['pitchM']/T-1)) if r else None})
 rs=[z for z in rows if z['axis']==i and z['role']=='geometry-reserve'];good=[r for r in rs if r['independentFit'] and abs(r['pitchRelativeDeviationPct'])<10 and r['samePitchBestPhaseMedianM']<.10]
 summary.append({'axis':i,'pitchM':T,'phase':phase,'allGeometryReserveCount':len(rs),'qualifiedPitchReserveCount':len(good),'reservedFixedPhaseMedianM':float(np.median([r['fixedWorldPhaseMedianM'] for r in rs])),'reservedBestPhaseMedianM':float(np.median([r['samePitchBestPhaseMedianM'] for r in rs])),'qualifiedPitch':len(good)>=3})
print(summary,flush=True)
for q in rows:print(q['axis'],q['name'],q['role'],round(q['independentFit']['pitchM'],3) if q['independentFit'] else None,round(q['fixedWorldPhaseMedianM'],3),round(q['samePitchBestPhaseMedianM'],3),flush=True)
rep={'orientationRadians':theta,'orientationDegreesModulo90':float(np.degrees(theta)),'trainCameras':len(train),'geometryReservedCameras':len(reserve),'axes':summary,'rows':rows,'limits':'Direct independent camera line measurements, exact same source photo set previously restricted to training. Four excluded source cameras only measure geometry; fixed world phase may be inaccurate under approximate pose. Do not promote absolute placement solely from pitch agreement.'}
(o/'rectangular-joints-1382-public.json').write_text(json.dumps(rep,indent=2))
