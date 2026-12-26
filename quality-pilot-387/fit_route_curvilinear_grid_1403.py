"""Fit a smooth source-measured paving orientation field and continuous
metric curvilinear coordinates along the entire route. Fit on native
training-role line families, reserve separate cameras for orientation and
joint pitch/phase validation. This is a geometric material coordinate
model; no actual physical render or exact survey claim."""
import json,numpy as np
from scipy.optimize import least_squares
from scipy.integrate import cumulative_trapezoid
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/route-native-joints-1399');o=p/'curved-1403';o.mkdir(exist_ok=True);M=json.load(open(p/'segments-1399-full-public.json'))['rows'];Q=json.load(open(p/'segments-1399-full-private.json'));B=json.load(open(p/'fit-1401/route-joints-1401-public.json'));E=np.asarray(json.load(open('quality-pilot-387/physical-walk-envelope-500.json'))['samples']);rows=[];train=set();reserve=set()
for t in B['tiles']:
 cam=sorted([q for q in M if q['tile']==t['tile'] and q['orthogonalFamilySegments']>=12 and q['familyWeightedFraction']>.55],key=lambda q:q['stationM'])
 for i,q in enumerate(cam):(reserve if i%3==1 else train).add(q['camera'])
R=[q for q in M if q['camera'] in train or q['camera'] in reserve];z=np.array([q['stationM'] for q in R]);ang=np.deg2rad([q['orientationDegModulo90'] for q in R]);T=np.array([q['camera'] in train for q in R]);zmin,zmax=float(E[0,0]),float(E[-1,0]);mid=(zmin+zmax)/2;scale=(zmax-zmin)/2
x=(z-mid)/scale;A=np.stack([x**k for k in range(4)],axis=1);a0=np.linalg.lstsq(A[T],ang[T],rcond=None)[0];fit=least_squares(lambda a:(A[T]@a-ang[T])/.025,a0,loss='soft_l1',f_scale=1.5);coef=fit.x;th=A@coef;err=abs(np.degrees(th-ang))
# Integrate actual slab direction (transverse theta) into a smooth center
# curve with x'(z)=-tan(theta). Anchor center curve to actual route by
# a robust median lateral offset, never replace navigation geometry.
zz=np.linspace(zmin-8,zmax+8,4097);xx=(zz-mid)/scale;theta=np.polynomial.polynomial.polyval(xx,coef);xc0=cumulative_trapezoid(-np.tan(theta),zz,initial=0.);arc0=cumulative_trapezoid(1/np.cos(theta),zz,initial=0.);offset=float(np.median(E[:,1]-np.interp(E[:,0],zz,xc0)));xc=xc0+offset;arc=arc0-np.interp(zmin,zz,arc0);xcCoef=np.polynomial.polynomial.polyfit(xx,xc,7);sCoef=np.polynomial.polynomial.polyfit(xx,arc,7)
dxCoef=np.polynomial.polynomial.polyder(xcCoef)/scale;d2Coef=np.polynomial.polynomial.polyder(dxCoef)/scale
def poly(a,z):return np.polynomial.polynomial.polyval((z-mid)/scale,a)
def uv(P):
 X=P[...,0];Z=P[...,1];zc=Z.copy()
 for _ in range(4):
  c=poly(xcCoef,zc);d=poly(dxCoef,zc);dd=poly(d2Coef,zc);f=(c-X)*d+zc-Z;df=1+d*d+(c-X)*dd;zc=np.clip(zc-f/np.maximum(df,.7),zmin-8,zmax+8)
 c=poly(xcCoef,zc);th=poly(coef,zc);u=(X-c)*np.cos(th)+(Z-zc)*np.sin(th);s=poly(sCoef,zc);return np.stack([u,s],-1)
G={}
for q in Q:
 if q['camera'] not in train and q['camera'] not in reserve:continue
 P=uv(np.asarray(q['endpointsXZ']));D=P[1]-P[0];D/=np.linalg.norm(D);axis=int(np.argmin(abs(D)))
 if abs(D[axis])>.13:continue
 G.setdefault((q['camera'],axis),[]).append((float(P[:,axis].mean()),q['lengthM']))
def cluster(p):
 cl=[]
 for x,w in sorted(p):
  if cl and x-cl[-1][0][-1]<.07:cl[-1][0].append(x);cl[-1][1].append(w)
  else:cl.append(([x],[w]))
 return np.array([np.average(a,weights=b) for a,b in cl if sum(b)>.60])
C={k:cluster(g) for k,g in G.items()}
def res(x,T,p):return abs((x/T-p+.5)%1-.5)*T
def fit1(x):
 if len(x)<4:return None
 best=None
 for T0 in np.linspace(.38,1.60,611):
  phases=(x/T0)%1;rr=res(x[:,None],T0,phases[None,:]);score=np.sum(np.exp(-(rr/.075)**2),0);j=int(np.argmax(score));inside=rr[:,j]<.095;idx=np.rint(x[inside]/T0-phases[j]);n=len(np.unique(idx))
  if n<3:continue
  val=score[j]-.30*max(0,int(idx.max()-idx.min()+1)-n)
  if best is None or val>best[0]:best=(val,T0,phases[j],inside)
 if best is None:return None
 _,T0,ph,inside=best;ii=np.rint(x[inside]/T0-ph);pitch,off=np.linalg.lstsq(np.c_[ii,np.ones(len(ii))],x[inside],rcond=None)[0]
 if not .38<pitch<1.6:return None
 return {'pitchM':float(pitch),'phase':float((off/pitch)%1),'fraction':float((res(x,pitch,(off/pitch)%1)<.095).mean())}
fits={k:fit1(x) for k,x in C.items()};summary=[];allrows=[]
for tile in B['tiles']:
 ids=[q['camera'] for q in R if q['tile']==tile['tile']];axes=[]
 for axis in (0,1):
  ft=[fits[(k,axis)] for k in ids if k in train and fits.get((k,axis)) and fits[(k,axis)]['fraction']>=.64]
  if len(ft)<3:axes.append({'axis':axis,'qualifiedPitch':False,'qualifiedWorldGrid':False});continue
  ps=np.array([q['pitchM'] for q in ft]);cl=max([ps[abs(ps/q-1)<.09] for q in ps],key=lambda v:(len(v),np.median(v)));pitch=float(np.median(cl));phasegrid=np.linspace(0,1,1001,endpoint=False);score=np.zeros(len(phasegrid))
  for k in ids:
   v=C.get((k,axis))
   if k in train and v is not None and len(v)>=3:score+=np.mean(np.exp(-(res(v[:,None],pitch,phasegrid[None,:])/.09)**2),0)
  phase=float(phasegrid[np.argmax(score)]);rr=[]
  for k in ids:
   x=C.get((k,axis))
   if x is None or len(x)<3:continue
   fixed=res(x,pitch,phase);r=res(x[:,None],pitch,phasegrid[None,:]);rel=np.min(np.median(r,axis=0));f=fits.get((k,axis));row={'tile':tile['tile'],'axis':axis,'camera':k,'role':'fit' if k in train else 'geometry-reserve','separatePitchM':f['pitchM'] if f else None,'fixedMedianM':float(np.median(fixed)),'fixedInlierFraction':float((fixed<.1).mean()),'bestPhaseMedianM':float(rel)};allrows.append(row)
   if k in reserve:rr.append(row)
  good=[q for q in rr if q['separatePitchM'] and abs(q['separatePitchM']/pitch-1)<.10 and q['bestPhaseMedianM']<.10];qual=bool(len(cl)/len(ft)>=.60 and len(rr)>=2 and len(good)>=max(2,int(np.ceil(.60*len(rr)))))
  med=float(np.median([q['fixedMedianM'] for q in rr])) if rr else None;frac=float(np.mean([q['fixedInlierFraction'] for q in rr])) if rr else None
  grid=bool(qual and med<.105 and frac>.58)
  old=next((q for q in tile['axes'] if q['axis']==axis),{})
  axes.append({'axis':axis,'pitchM':pitch,'phase':phase,'trainingPitchConsensusFraction':len(cl)/len(ft),'reservedCameras':len(rr),'qualifiedPitchReservedCameras':len(good),'reservedFixedPhaseMedianM':med,'reservedFixedPhaseMeanInlierFraction':frac,'qualifiedPitch':qual,'qualifiedWorldGrid':grid,'straightTilePreviousPitchM':old.get('pitchM'),'straightTilePreviousFixedPhaseMedianM':old.get('reservedFixedPhaseMedianM'),'straightTilePreviousQualifiedGrid':old.get('qualifiedWorldGrid',False)})
 summary.append({'tile':tile['tile'],'axes':axes});print(summary[-1],flush=True)
rep={'coordinateModel':{'zMidM':mid,'zScaleM':scale,'thetaPolynomialAscending':coef.tolist(),'centerXPolynomialAscending':xcCoef.tolist(),'arcPolynomialAscending':sCoef.tolist(),'centerCurveRMSApproximationM':float(np.sqrt(np.mean((poly(xcCoef,zz)-xc)**2))),'routeCenterMedianAbsOffsetM':float(np.median(abs(E[:,1]-poly(xcCoef,E[:,0]))))},'orientationFitCameras':int(T.sum()),'orientationReserveCameras':int((~T).sum()),'orientationReserveMedianDeg':float(np.median(err[~T])),'orientationReserveP95Deg':float(np.quantile(err[~T],.95)),'tiles':summary,'qualifiedCurvedPitchFamilies':sum(a.get('qualifiedPitch',False) for t in summary for a in t['axes']),'qualifiedCurvedWorldGridFamilies':sum(a.get('qualifiedWorldGrid',False) for t in summary for a in t['axes']),'cameraAxisRows':allrows,'limits':'Source-measured smooth orientation, numerical curvilinear coordinate inversion; navigation geometry unchanged. Slab pitch and phase evaluated on reserved training-role cameras. Curved material coordinate approximation, no actual appearance render.'};(o/'curved-grid-1403-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k not in ('tiles','cameraAxisRows')},flush=True)
im=Image.new('RGB',(1300,650),'#20242a');dr=ImageDraw.Draw(im);dr.text((26,10),'Native source route paving direction: fit and independent camera reserve',fill='white');xmin,xmax=20,1280;ymin,ymax=55,580
def xy(a,b):return xmin+(a-zmin)/(zmax-zmin)*(xmax-xmin),ymin+(10-b)/40*(ymax-ymin)
for a in range(-200,301,50):x,y=xy(a,0);dr.line((x,ymin,x,ymax),fill='#3b4350');dr.text((x-13,585),str(a)+'m',fill='white')
for a in range(-30,11,5):x,y=xy(zmin,a);dr.line((xmin,y,xmax,y),fill='#3b4350');dr.text((1,y-6),str(a)+'°',fill='white')
dr.line([xy(a,b) for a,b in zip(zz,np.degrees(theta))],fill='#d5e8f0',width=3)
for a,b,t in zip(z,np.degrees(ang),T):
 x,y=xy(a,b);dr.ellipse((x-3,y-3,x+3,y+3),fill='#48ca8b' if t else '#f3b846')
dr.text((30,620),'Green fit source, amber geometry-reserved source; curve is not a navigation centerline.',fill='white');im.save(o/'curved-orientation-1403.jpg',quality=94)
