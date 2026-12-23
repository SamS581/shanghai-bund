"""Robust similarity alignment of owner-authorized SfM camera components.
GPS horizontal positions constrain scale and yaw. Camera-average up and
photograph headings provide a rough gravity/rotation check. Vertical datum
is deliberately unspecified because GPS altitude and walkway height vary.
Only aggregate diagnostics are published by default, not private EXIF.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('private_results',type=Path);p.add_argument('private_metadata',type=Path);p.add_argument('report',type=Path);a=p.parse_args()
meta={r['relativeImage']:r for r in json.loads(a.private_metadata.read_text())}
models=json.loads(a.private_results.read_text());rng=np.random.default_rng(2026);lat0,lon0=31.2397,121.48613;mx=111320*math.cos(math.radians(lat0))
def norm(x):return x/np.linalg.norm(x)
def fit(A,B):
 a,b=A.mean(0),B.mean(0);X=A-a;Y=B-b
 u,s,vt=np.linalg.svd(X.T@Y);d=np.eye(2);d[1,1]=np.linalg.det(u@vt);R=u@d@vt
 scale=(s*d.diagonal()).sum()/np.sum(X*X)
 return scale,R,b-scale*a@R
out=[]
for m in models:
 views=[v for v in m['views'] if v['name'] in meta and meta[v['name']]['gpsLat'] is not None and meta[v['name']]['gpsLon'] is not None]
 row={'model':m['model'],'registered':m['registered'],'points':m['points'],'reprojection_px':m['reprojection_px'],'intrinsicGroups':len(m['cameras'])}
 if len(views)<4:row.update(accepted=False,reason='fewer than four geotagged registered cameras');out.append(row);continue
 C=np.array([v['center'] for v in views]);P=np.array([v['pose'] for v in views]);B=np.array([[(meta[v['name']]['gpsLon']-lon0)*mx,(lat0-meta[v['name']]['gpsLat'])*111125] for v in views])
 up=norm(-np.mean(P[:,1,:3],axis=0));f=norm(np.cross(up,[1,0,0])) if abs(up[0])<.85 else norm(np.cross(up,[0,0,1]));g=norm(np.cross(up,f));basis=np.column_stack([f,g]);A=C@basis
 # Fit a proper or reflected horizontal basis, retaining the choice with
 # physically plausible headings. Up vector orientation stays unchanged.
 best=None
 for flip in [1,-1]:
  Q=A*np.array([1,flip])
  for _ in range(500):
   ids=rng.choice(len(Q),2,replace=False)
   if np.linalg.norm(Q[ids[1]]-Q[ids[0]])<1e-8 or np.linalg.norm(B[ids[1]]-B[ids[0]])<3:continue
   s,R,t=fit(Q[ids],B[ids]);pred=s*Q@R+t;err=np.linalg.norm(pred-B,axis=1);ins=err<10
   if ins.sum()<3:continue
   # Use actual EXIF direction as extra independent constraint to reject
   # reflected or wrongly rotated fits.
   dirs=P[:,2,:3]@basis*np.array([1,flip])@R;angle=np.degrees(np.arctan2(dirs[:,0],-dirs[:,1]))%360
   head=np.array([meta[v['name']]['gpsDirection'] for v in views]);he=np.abs((angle-head+180)%360-180);score=(ins.sum(),-float(np.median(he[ins])),-float(np.median(err[ins])))
   if best is None or score>best[0]:best=(score,flip,ins)
 if best is None:row.update(accepted=False,reason='no robust GPS consensus');out.append(row);continue
 _,flip,ins=best;Q=A*np.array([1,flip]);s,R,t=fit(Q[ins],B[ins]);err=np.linalg.norm(s*Q@R+t-B,axis=1)
 chosen=np.flatnonzero(ins);hold=[]
 for i in chosen:
  keep=chosen[chosen!=i]
  if len(keep)<2:continue
  hS,hR,hT=fit(Q[keep],B[keep]);hold.append(float(np.linalg.norm(hS*Q[i]@hR+hT-B[i])))
 dirs=P[:,2,:3]@basis*np.array([1,flip])@R;angle=np.degrees(np.arctan2(dirs[:,0],-dirs[:,1]))%360
 head=np.array([meta[v['name']]['gpsDirection'] for v in views]);he=np.abs((angle-head+180)%360-180)
 span=max(np.linalg.norm(B[i]-B[j]) for i in chosen for j in chosen)
 med=float(np.median(hold)) if hold else None
 row.update(gpsInliers=int(ins.sum()),gpsInlierMedianM=float(np.median(err[ins])),gpsLeaveOneOutMedianM=med,gpsInlierSpanM=float(span),medianHeadingDisagreementDeg=float(np.median(he[ins])),verticalDatum='not estimated',accepted=bool(ins.sum()>=4 and med is not None and med<10 and np.median(he[ins])<25 and span>15))
 # The accepted judgment is conservative; report aggregate only.
 print(row,flush=True);out.append(row)
a.report.write_text(json.dumps({'source':'Owner-authorized 2025 photos; aggregate diagnostics only','models':out},indent=2)+'\n')
