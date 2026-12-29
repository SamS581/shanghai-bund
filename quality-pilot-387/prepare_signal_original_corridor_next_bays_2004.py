"""Reproject visible rail top contours from training-only source annotations
onto the measured nearby pier-height plane. Approximate rail height remains
an assumption. Fit source-like bowed bays without treating each traced
pixel as independent triangulated depth."""
import json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
C={q['row']:q for q in json.load(open(R/'original-corridor-next-rail-reference-cameras-private.json'))}
P={q['name']:q for q in json.load(open(R/'original-corridor-next-pier-triangulation-private.json'))};D=json.load(open(R/'original-corridor-next-deck-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
rail=np.array(D['rail']);shore=np.array(D['shore']);st=np.linspace(D['stationStart'],D['stationEnd'],len(rail));tree=cKDTree(rail[:,:2]);outward=shore[:,:2]-rail[:,:2];outward/=np.linalg.norm(outward,axis=1)[:,None]
tracks=json.load(open(R/'original-corridor-next-bay-annotations-private.json'))
result=[]
for a,b,i,pts in tracks:
 q=C[i];assert q['part']=='train';va=np.array(P[a]['base']['world']);vb=np.array(P[b]['base']['world']);cam=B@np.asarray(q['cameraLocalM']);A=np.asarray(q['cameraFrame']);pts=np.asarray(pts);ray=np.c_[(pts-q['principal'])/q['focalPx'],np.ones(len(pts))]@A@B.T
 z=(va[2]+vb[2])/2-.17;v=cam+(z-cam[2])*ray/ray[:,2,None];_,j=tree.query(v[:,:2]);offset=np.sum((v[:,:2]-rail[j,:2])*outward[j],axis=1)
 sa=P[a]['base']['station'];sb=P[b]['base']['station'];assert sa<sb
 # Fit by robust station-bin median; endpoints use actual triangulated pier
 # axes. Continuous curved rail/sidewalk footprint inferred between points.
 saidx=np.argmin(abs(st-sa));sbidx=np.argmin(abs(st-sb));oa=float((va[:2]-rail[saidx,:2])@outward[saidx]);ob=float((vb[:2]-rail[sbidx,:2])@outward[sbidx])
 S=[sa];O=[oa]
 for k in sorted(set(j)):
  if sa+.6<st[k]<sb-.6:S.append(float(st[k]));O.append(float(np.median(offset[j==k])))
 S.append(sb);O.append(ob)
 # Avoid unstable extreme extrapolation; honor 1.4m visible bay projection.
 fit=PchipInterpolator(S,np.clip(O,-1.4,4.0));ss=np.linspace(sa,sb,100)
 result.append(dict(piers=[a,b],trainRow=i,railTopPlaneZ=float(z),station=ss.tolist(),offsetM=fit(ss).tolist(),samples=len(pts),maxOutwardM=float(max(fit(ss))),limits='One training-view top-rail trace intersects approximate pier-supported horizontal plane; bay profile is inferred, not independent metric triangulation.'))
 print(a,b,'range',sa,sb,'maximum',max(fit(ss)),flush=True)
(R/'original-corridor-next-bay-fits-private.json').write_text(json.dumps(result,indent=2))
