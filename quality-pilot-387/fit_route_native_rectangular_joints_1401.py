"""Fit direct native source individual-camera line geometry along entire
route. Geometry-reserved source camera split independent of fits; no
whole appearance reserve source in training. Distinguish pitch from fixed
world phase; no physical material promotion without actual rendered checks."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/route-native-joints-1399');o=p/'fit-1401';o.mkdir(exist_ok=True);Q=json.load(open(p/'segments-1399-full-private.json'));M=json.load(open(p/'segments-1399-full-public.json'))['rows'];tiles=sorted({z['tile'] for z in M if z['tile']!='endpoint'});allrows=[];summary=[]
def angular(a,b):return abs(np.angle(np.exp(4j*(a-b)))/4)
def residual(x,T,phase):return abs((x/T-phase+.5)%1-.5)*T
def clusters(q,n):
 points=[]
 for z in q:
  P=np.array(z['endpointsXZ']);dv=P[1]-P[0];dv/=np.linalg.norm(dv)
  if abs(dv@n)>.13:continue
  points.append((float(P.mean(0)@n),z['lengthM']))
 cl=[]
 for x,w in sorted(points):
  if cl and x-cl[-1][0][-1]<.070:cl[-1][0].append(x);cl[-1][1].append(w)
  else:cl.append(([x],[w]))
 return np.array([np.average(a,weights=b) for a,b in cl if sum(b)>.60])
def fit_1d(x):
 if len(x)<4:return None
 best=[]
 for T in np.linspace(.38,1.60,611):
  phases=(x/T)%1;rr=residual(x[:,None],T,phases[None,:]);score=np.sum(np.exp(-(rr/.075)**2),axis=0);j=int(np.argmax(score));r=rr[:,j];inside=r<.095;ii=np.rint(x[inside]/T-phases[j]);nu=len(np.unique(ii))
  if nu<3:continue
  missing=max(0,int(ii.max()-ii.min()+1)-nu);merit=score[j]-.30*missing
  best.append((merit,T,phases[j],inside))
 if not best:return None
 _,T,ph,inside=max(best,key=lambda z:z[0]);ii=np.rint(x[inside]/T-ph);pitch,offset=np.linalg.lstsq(np.c_[ii,np.ones(len(ii))],x[inside],rcond=None)[0]
 if not .38<pitch<1.6:return None
 phase=(offset/pitch)%1;rr=residual(x,pitch,phase);return {'pitchM':float(pitch),'phase':float(phase),'medianResidualM':float(np.median(rr)),'inlierFraction':float((rr<.095).mean()),'centers':len(x)}
for tile in tiles:
 cam=sorted([z for z in M if z['tile']==tile and z['orthogonalFamilySegments']>=12 and z['familyWeightedFraction']>.55],key=lambda z:z['stationM']);N=len(cam)
 if N<5:summary.append({'tile':tile,'usableCameras':N,'qualifiedOrientation':False,'axes':[],'reason':'too few cameras'});continue
 train={z['camera'] for i,z in enumerate(cam) if i%3!=1};reserve={z['camera'] for i,z in enumerate(cam) if i%3==1};theta=float(np.angle(np.mean([np.exp(4j*np.deg2rad(z['orientationDegModulo90'])) for z in cam if z['camera'] in train]))/4)
 dev=[float(np.degrees(angular(np.deg2rad(z['orientationDegModulo90']),theta))) for z in cam if z['camera'] in reserve];qualAng=bool(len(dev)>=2 and np.median(dev)<2.5 and max(dev)<6.0);axes=[np.array([np.cos(theta),np.sin(theta)]),np.array([-np.sin(theta),np.cos(theta)])];A=[]
 for k,n in enumerate(axes):
  cs={z['camera']:clusters([s for s in Q if s['camera']==z['camera']],n) for z in cam};fits={id:fit_1d(x) for id,x in cs.items() if len(x)>=4};ft=[f for id,f in fits.items() if id in train and f and f['inlierFraction']>=.64]
  if len(ft)<3:A.append({'axis':k,'qualifiedPitch':False,'qualifiedWorldGrid':False,'reason':'insufficient fitted training cameras'});continue
  # Candidate pitch median of majority cluster (avoid averaging a 1/2
  # harmonic and a full interval). Use fit cameras only.
  pitches=np.array([z['pitchM'] for z in ft]);clustersP=[pitches[abs(pitches/v-1)<.09] for v in pitches];cl=max(clustersP,key=lambda z:(len(z),np.median(z)));T=float(np.median(cl));trainingConsensus=len(cl)/len(ft);phasegrid=np.linspace(0,1,1001,endpoint=False)
  score=np.zeros(len(phasegrid))
  for id in train:
   if len(cs[id])<3:continue
   score+=np.mean(np.exp(-(residual(cs[id][:,None],T,phasegrid[None,:])/.090)**2),axis=0)
  phase=float(phasegrid[np.argmax(score)]);rs=[]
  for z in cam:
   id=z['camera'];x=cs[id];f=fits.get(id)
   if len(x)<3:continue
   fixed=residual(x,T,phase);test=residual(x[:,None],T,phasegrid[None,:]);bestphase=phasegrid[np.argmin(np.median(test,axis=0))];rel=residual(x,T,bestphase)
   row={'tile':tile,'axis':k,'camera':id,'stationM':z['stationM'],'role':'fit' if id in train else 'geometry-reserve','centers':len(x),'separatePitchFitM':f['pitchM'] if f else None,'separatePitchFitFraction':f['inlierFraction'] if f else None,'fixedPhaseMedianM':float(np.median(fixed)),'fixedPhaseInlierFraction':float((fixed<.10).mean()),'samePitchBestPhaseMedianM':float(np.median(rel))}
   allrows.append(row)
   if id in reserve:rs.append(row)
  good=[r for r in rs if r['separatePitchFitM'] and abs(r['separatePitchFitM']/T-1)<.10 and r['samePitchBestPhaseMedianM']<.10]
  # A camera may have a half-harmonic due staggered joints: it does not
  # count as corroboration unless its separately selected pitch agrees.
  qualify=bool(qualAng and trainingConsensus>=.60 and len(rs)>=2 and len(good)>=max(2,int(np.ceil(.60*len(rs)))))
  phaseMed=float(np.median([q['fixedPhaseMedianM'] for q in rs])) if rs else None;phaseFrac=float(np.mean([q['fixedPhaseInlierFraction'] for q in rs])) if rs else None;grid=bool(qualify and phaseMed<.105 and phaseFrac>.58)
  A.append({'axis':k,'pitchM':T,'phase':phase,'trainingSeparateFits':len(ft),'trainingPitchConsensusFraction':trainingConsensus,'reservedCameras':len(rs),'pitchQualifiedReservedCameras':len(good),'reservedFixedPhaseMedianM':phaseMed,'reservedFixedPhaseMeanInlierFraction':phaseFrac,'qualifiedPitch':qualify,'qualifiedWorldGrid':grid})
 row={'tile':tile,'usableCameras':N,'trainCameras':len(train),'geometryReservedCameras':len(reserve),'orientationRadians':theta,'orientationDegModulo90':float(np.degrees(theta)),'reservedOrientationMedianDeg':float(np.median(dev)),'reservedOrientationMaxDeg':float(max(dev)),'qualifiedOrientation':qualAng,'axes':A};summary.append(row);print(row,flush=True)
rep={'tiles':summary,'cameraAxisRows':allrows,'qualifiedOrientationTiles':sum(z['qualifiedOrientation'] for z in summary),'qualifiedPitchFamilies':sum(a.get('qualifiedPitch',False) for z in summary for a in z['axes']),'qualifiedFixedWorldFamilies':sum(a.get('qualifiedWorldGrid',False) for z in summary for a in z['axes']),'limits':'Direct individual original camera lines, route tile fit with held-out geometry camera groups, prior ground surface calibration approximate. Separate pitch vs fixed phase; no selected physical material nor actual image appearance test.'};(o/'route-joints-1401-public.json').write_text(json.dumps(rep,indent=2))
# A source-derived summary without personal photo imagery.
im=Image.new('RGB',(1280,620),'#25262a');g=ImageDraw.Draw(im);g.text((20,15),'Native route stone dimensions: camera-reserved validation',fill='white');g.text((20,40),'Green = fixed world pitch/phase qualifies; yellow = dimensions only; grey = insufficient independent support',fill='white')
for i,q in enumerate(summary):
 y=68+i*39;g.text((20,y+10),q['tile']+f" | {q['usableCameras']} cameras",fill='white');g.text((205,y+10),f"{q.get('orientationDegModulo90',0):.1f}°",fill='white')
 for j,a in enumerate(q['axes']):
  x=315+j*475;col=(42,125,81) if a.get('qualifiedWorldGrid') else (146,111,31) if a.get('qualifiedPitch') else (75,76,79);g.rectangle((x,y,x+450,y+30),fill=col)
  if 'pitchM' in a:g.text((x+6,y+10),f"{a['pitchM']:.3f} m | fixed residual {a['reservedFixedPhaseMedianM']:.3f} m | {a['pitchQualifiedReservedCameras']}/{a['reservedCameras']} pitches",fill='white')
  else:g.text((x+6,y+10),'insufficient support',fill='white')
im.save(o/'route-joints-1401-summary.jpg',quality=94)
