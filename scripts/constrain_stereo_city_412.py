"""Conservative structural audit: reject tall stereo candidates likely to be
misassigned from a neighboring known tower or podium. Do not raise named,
published or existing modeled landmarks. No unsupported skyline invented."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387');r=json.load(open(p/'stereo-context-412/report.json'));bs=[q for q in json.load(open(p/'context-406.json'))['buildings'] if q['bank']=='east'];B={q['id']:q for q in bs};special=[np.asarray(a['axisXZ']) for a in json.load(open('release382/Full-scene/scene-manifest.json'))['upperLandmarks']['axes']];special.append(np.asarray(json.load(open('release382/Full-scene/scene-manifest.json'))['pearlLandmark']['axisXZ']))
def center(q):return np.mean(q['ring'],axis=0)
def area(q):
 a=np.asarray(q['ring']);return abs(np.sum(a[:,0]*np.roll(a[:,1],-1)-a[:,1]*np.roll(a[:,0],-1))*.5)
def dist(q,pt):
 a=np.asarray(q['ring']);b=np.roll(a,-1,axis=0);d=b-a;t=np.clip(np.sum((pt-a)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),.001),0,1);return float(np.linalg.norm(a+d*t[:,None]-pt,axis=1).min())
keep=[];reject=[]
for h in r['estimatedHeightCorrections']:
 b=B[h['id']];c=center(b);new=h['estimatedNewHeightM'];near=[(float(dist(q,c)),q['id'],q['height']) for q in bs if q['id']!=h['id'] and q['height']>=new*.65 and q['height']>=70];near.sort()
 reason=None
 if min(np.linalg.norm(c-v) for v in special)<100:reason='near major known tower, likely podium/misattributed facade'
 elif new>190 and area(b)<650:reason='large inferred height on narrow unlabelled footprint'
 elif near and near[0][0]<42:reason='near already tall mapped building, ambiguous stereo assignment'
 elif new>280:reason='very large unsurveyed height increase'
 if reason:reject.append({**h,'reason':reason,'footprintM2':area(b),'nearestTall':near[:1]});continue
 keep.append({**h,'footprintM2':area(b),'nearestTall':near[:1]})
planes=[];pReject=[]
for a in r['acceptedUnmappedFrontPlanes']:
 c=np.asarray(a['frontCenterXZ']);near=sorted((dist(q,c),q['id'],q['height']) for q in bs if q['height']>=a['estimatedRoofM']*.65 and q['height']>70)
 if min(np.linalg.norm(c-v) for v in special)<120 or (near and near[0][0]<42) or a['estimatedRoofM']>280:pReject.append({**a,'reason':'near known tall mass or excessive inferred unknown height'});continue
 planes.append({**a,'inferredThicknessM':min(25.,max(10.,(a['alongRangeM'][1]-a['alongRangeM'][0])*.42))})
out={'acceptedHeightCandidates':keep,'rejectedHeightCandidates':reject,'acceptedFrontVolumeCandidates':planes,'rejectedFrontVolumes':pReject,'limits':'Conservative exclusion of stereo points likely assigned to neighboring tall buildings. Candidate heights are supported by independent reference depth maps, not verified roof survey; volume thickness and lower parts inferred.'}
(p/'stereo-context-412/constrained-report.json').write_text(json.dumps(out,indent=2));print('accepted height',len(keep),'planes',len(planes));print([(q['id'],q['oldHeightM'],q['estimatedNewHeightM']) for q in keep]);print([(q['id'],q['estimatedRoofM']) for q in planes])
