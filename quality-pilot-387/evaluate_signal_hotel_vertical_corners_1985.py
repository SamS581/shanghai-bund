"""Independent actual whole-photo vertical edge test for candidate
hotel architecture corners. No source reserve marks modify the fit."""
import numpy as np,json
from pathlib import Path
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=json.load(open(O/'hotel-architecture-corner-fit-private.json'));cams=json.load(open(O/'hotel-wall-reserve-camera-private.json'));marks=json.load(open(O/'hotel-architecture-reserve-manual-corner-marks-private.json'));old=np.array(P['priorCornersXZ']);new=np.array(P['fittedCornersXZ']);out=[]
for i,q in cams.items():
 m=marks[i];A=np.array(q['frame']);K=np.array(q['K']);C=np.array(q['centerMap']);rows=[]
 for k,pts in enumerate(m['edges']):
  if pts is None:continue
  uv=np.array(m['origin'])+np.array(pts)/np.array(m['scale']);errs=[]
  for points in [old,new]:
   p=points[k];V=np.array([[p[0],h,p[1]]for h in [34,66]]);z=(V-C)@A.T;pix=z[:,:2]/z[:,2,None]*K[0,0]+K[:2,2];d=pix[1]-pix[0];normal=np.array([-d[1],d[0]])/np.linalg.norm(d);errs.append(abs((uv-pix[0])@normal).tolist())
  rows.append({'corner':k,'priorNativePx':errs[0],'candidateNativePx':errs[1]})
 a=np.concatenate([r['priorNativePx']for r in rows]);b=np.concatenate([r['candidateNativePx']for r in rows]);out.append({'reserveRow':int(i),'marks':len(a),'priorMedianPx':float(np.median(a)),'candidateMedianPx':float(np.median(b)),'edges':rows})
 print(i,round(np.median(a),2),round(np.median(b),2),a.round(1),b.round(1))
(O/'hotel-architecture-corner-reserve-evaluation-public.json').write_text(json.dumps({'limits':'Actual native reserve photo manual vertical edge marks; not used for source training. Candidate XZ fits straight vertical edge only, does not yet resolve roof heights or connect all physical architectural faces.','rows':out},indent=2))
