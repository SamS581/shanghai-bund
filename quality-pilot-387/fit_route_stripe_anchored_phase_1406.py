"""Test whether independently fitted broad dark stripe edges improve
absolute short-axis paving grid phase. Train line centers + train-only
band edges, reserved native camera joint lines unchanged. Use actual
geometry-reserve score to reject weaker phase solutions."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387/route-native-joints-1399');o=p/'stripe-anchored-1406';o.mkdir(exist_ok=True);Q=json.load(open(p/'segments-1399-full-private.json'));M=json.load(open(p/'segments-1399-full-public.json'))['rows'];F=json.load(open(p/'fit-1401/route-joints-1401-public.json'));B={q['tile']:q for q in json.load(open(p/'stripe-1402/route-stripes-1402-public.json'))['tiles']}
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
rows=[]
for t in F['tiles']:
 name=t['tile'];a=next((z for z in t['axes'] if z['axis']==1),None);b=B.get(name)
 if not a or not a.get('qualifiedPitch') or not b or not b['qualifiedBandCandidate']:continue
 theta=t['orientationRadians'];n=np.array([-np.sin(theta),np.cos(theta)]);T=a['pitchM'];old=a['phase'];cam=sorted([z for z in M if z['tile']==name and z['orthogonalFamilySegments']>=12 and z['familyWeightedFraction']>.55],key=lambda z:z['stationM']);train={z['camera'] for i,z in enumerate(cam) if i%3!=1};reserve={z['camera'] for i,z in enumerate(cam) if i%3==1}
 C={z['camera']:clusters([q for q in Q if q['camera']==z['camera']],n) for z in cam};edges=np.array([x for z in b['bands'] for x in [z['centerVM']-z['widthM']/2,z['centerVM']+z['widthM']/2]]);P=np.linspace(0,1,1001,endpoint=False)
 line=0.
 for k in train:
  if len(C[k])<3:continue
  line+=np.mean(np.exp(-(residual(C[k][:,None],T,P[None,:])/.09)**2),0)
 es=np.mean(np.exp(-(residual(edges[:,None],T,P[None,:])/.12)**2),0)
 # Band edges are weaker than direct grout points; use modest 1.5-camera
 # equivalent weight, chosen independent of reserve metrics.
 phase=float(P[np.argmax(line+1.5*es)])
 ev=[]
 for k in reserve:
  x=C[k]
  if len(x)<3:continue
  a0=residual(x,T,old);a1=residual(x,T,phase);ev.append({'camera':k,'lineCenters':len(x),'priorMedianM':float(np.median(a0)),'anchoredMedianM':float(np.median(a1)),'priorFractionWithin10cm':float((a0<.10).mean()),'anchoredFractionWithin10cm':float((a1<.10).mean())})
 if len(ev)<2:continue
 m0=float(np.median([z['priorMedianM'] for z in ev]));m1=float(np.median([z['anchoredMedianM'] for z in ev]));f0=float(np.mean([z['priorFractionWithin10cm'] for z in ev]));f1=float(np.mean([z['anchoredFractionWithin10cm'] for z in ev]));qualified=bool(m1<m0*.85 and f1>f0+.04 and m1<.105 and f1>.58)
 # Preserve strong previous exact world grid unless the candidate
 # improves independent camera line geometry, not source color.
 selected=phase if qualified else old;exact=qualified or a['qualifiedWorldGrid']
 bands=[]
 for q in b['bands']:
  lo=q['centerVM']-q['widthM']/2;hi=q['centerVM']+q['widthM']/2;ls=(round(lo/T-selected)+selected)*T;hs=(round(hi/T-selected)+selected)*T
  # Snap only if both measured broad boundaries are within 0.15 m and
  # interval remains nonzero, otherwise preserve direct band interval.
  snap=bool(exact and abs(ls-lo)<.15 and abs(hs-hi)<.15 and hs>ls+.25);bands.append({'measuredStartVM':lo,'measuredEndVM':hi,'candidateStartVM':ls if snap else lo,'candidateEndVM':hs if snap else hi,'snappedToQualifiedGrid':snap})
 row={'tile':name,'pitchM':T,'oldPhase':old,'anchoredCandidatePhase':phase,'selectedPhase':selected,'priorFixedPhaseQualified':a['qualifiedWorldGrid'],'newFixedPhaseQualified':qualified,'selectedFixedPhaseQualified':exact,'priorReservedMedianM':m0,'anchoredReservedMedianM':m1,'priorWithin10cm':f0,'anchoredWithin10cm':f1,'snappedBands':sum(v['snappedToQualifiedGrid'] for v in bands),'bands':bands,'reserveRows':ev};rows.append(row);print({k:v for k,v in row.items() if k not in ('bands','reserveRows')},flush=True)
rep={'tiles':rows,'newQualifiedPhaseImprovements':sum(z['newFixedPhaseQualified'] for z in rows),'newlyQualifiedPreviouslyUncertainPhase':sum(z['newFixedPhaseQualified'] and not z['priorFixedPhaseQualified'] for z in rows),'snappedBands':sum(z['snappedBands'] for z in rows),'limits':'Train broad stripe edges as weak absolute short-axis phase controls; independent native source camera joint-line validation; source band boundary snaps bounded to 15 cm and only with qualified phase. Actual appearance comparison still required.'};(o/'stripe-anchored-phase-1406-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='tiles'},flush=True)
