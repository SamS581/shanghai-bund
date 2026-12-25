"""Static pier, rail and stair nosing points measured in native training crops.
Manual picks interpreted at native 1536 resolution; no whole-photo holdout
points. Reject inconsistent features rather than claiming unavailable width."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387/stairs-profile-564');C={q['label'].split('-train')[0]:q for q in json.load(open(p/'cases-private.json'))}
obs={
'capFrontL':{'-55.91':(713,771),'-58.63':(935,742),'-61.62':(1174,743)},
'capBackL':{'-55.91':(716,750),'-58.63':(924,725),'-61.62':(1149,725)},
'pierBaseL':{'-55.91':(715,864),'-58.63':(931,824),'-61.62':(1148,833)},
'post1Top':{'-55.91':(692,779),'-58.63':(906,748),'-61.62':(1128,750)},
'post1Base':{'-55.91':(696,855),'-58.63':(908,822),'-61.62':(1116,825)},
'post2Top':{'-55.91':(577,817),'-58.63':(796,771),'-61.62':(1019,772)},
'post2Base':{'-55.91':(585,882),'-58.63':(807,851),'-61.62':(1015,845)},
'T1':{'-55.91':(691,860),'-58.63':(894,831),'-61.62':(1106,826)},
'T2':{'-55.91':(657,868),'-58.63':(863,833),'-61.62':(1076,833)},
'T3':{'-55.91':(622,877),'-58.63':(839,838),'-61.62':(1048,839)},
'T4':{'-55.91':(586,886),'-58.63':(812,848),'-61.62':(1018,848)},
'T1inner':{'-55.91':(679,940),'-58.63':(926,884),'-61.62':(1160,867)},
'T2inner':{'-55.91':(643,957),'-58.63':(891,899),'-61.62':(1129,870)},
'T3inner':{'-55.91':(597,957),'-58.63':(862,898),'-61.62':(1100,875)},
}
def tri(O):
 A=np.zeros((3,3));b=np.zeros(3)
 for k,pt in O.items():
  q=C[k];r=np.r_[(np.asarray(pt)+.5-q['size']/2)/q['focalPx'],1]@np.asarray(q['RworldToCamera']);r/=np.linalg.norm(r);N=np.eye(3)-np.outer(r,r);A+=N;b+=N@q['C']
 P=np.linalg.solve(A,b);e=[]
 for k,pt in O.items():
  q=C[k];v=(P-q['C'])@np.asarray(q['RworldToCamera']).T;uv=q['focalPx']*v[:2]/v[2]+q['size']/2-.5;e.append(float(np.linalg.norm(uv-pt)))
 return P,e
rows=[]
for n,O in obs.items():
 P,e=tri(O);rows.append({'feature':n,'P':P.tolist(),'residualPx':e,'accepted':bool(np.median(e)<7 and max(e)<10)})
r={q['feature']:q for q in rows};t=np.array([r[f'T{i}']['P'] for i in range(1,5)]);assert all(r[f'T{i}']['accepted'] for i in range(1,5))
dt=-np.diff(t[:,2]);dh=-np.diff(t[:,1]);data={'tracks':rows,'medianGoingM':float(np.median(dt)),'medianRiseM':float(np.median(dh)),'outerTreadSpanM':float(t[0,2]-t[-1,2]),'outerTreadDropM':float(t[0,1]-t[-1,1]),'innerEdgeMeasured':False,'limits':'Four consecutive outer tread edges triangulated across 3 native train views. Lower run and width remain ambiguous; no whole-photo holdout used.'}
(p/'stair-nosing-measurements-private.json').write_text(json.dumps(data,indent=2));pub={k:v for k,v in data.items() if k!='tracks'};pub['featureTracks']=[{k:v for k,v in a.items() if k!='P'} for a in rows];(p/'stair-nosing-measurements-public.json').write_text(json.dumps(pub,indent=2));print(pub)
