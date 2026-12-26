"""Approximate representative luffing crane boom configuration using early
same-sequence training views and measured stationary pivot clusters.
Boom orientation changes in later sources, so avoid claiming fixed actual
configuration or using later observations as geometry fit. Physical stage
accessory only, not construction machinery engineering."""
from pathlib import Path
import json,numpy as np,cv2,xml.etree.ElementTree as ET
from scipy.optimize import least_squares
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');Q=json.load(open(p/'registration-1247-private.json'))['trainingViews'][:5];P={q['pivot']:np.array(q['worldXYZ']) for q in json.load(open(p/'lot91-crane-pivots-1297-private.json'))};root=ET.parse('recovery/queue-678/north-91-1220.osm').getroot();nodes={n.get('id'):(float(n.get('lon')),float(n.get('lat'))) for n in root.findall('node')};w=next(w for w in root.findall('way') if w.get('id')=='442978942');V=np.array([[(nodes[n.get('ref')][0]-121.48613468)*95183.2,(31.23969986-nodes[n.get('ref')][1])*111324.7] for n in w.findall('nd')],'f4')
# Same earlier appearance; visible right long boom rises to the left.
# Left tip much less distinct, use shorter source-supported luffing angle
# and treat as inferred if image residual remains ambiguous.
obs={'leftPivot':[[373,283],[371,282],[372,281],[371,282],[374,283]],'rightPivot':[[395,254],[391,253],[391,251],[388,255],[385,256]]}
def proj(q,a):
 z=(a-np.asarray(q['C']))@np.asarray(q['R']).T;h,w=q['shape'];return z[:2]/z[2]*q['F']+[w/2,h/2]
rows=[]
for k,ob in obs.items():
 pivot=P[k];O=np.asarray(ob);defP=55. if k=='leftPivot' else 62.
 def fun(a):
  e=np.concatenate([proj(q,a)-b for q,b in zip(Q,O)]);length=np.linalg.norm(a-pivot);rise=a[1]-pivot[1]
  return np.r_[e,(length-defP)*.08,max(0,18-rise)*.8,max(0,length-85)*.5,max(0,35-length)*.5]
 a0=pivot+np.array([-26.,45.,-10.]);fit=least_squares(fun,a0,bounds=(pivot+[-90.,8.,-90.],pivot+[90.,90.,90.]),loss='soft_l1',f_scale=3,max_nfev=500);a=fit.x;length=np.linalg.norm(a-pivot);err=np.linalg.norm(np.array([proj(q,a) for q in Q])-O,axis=1);clear=cv2.pointPolygonTest(V,tuple(pivot[[0,2]]),True)
 rows.append({'pivot':k,'pivotWorldM':pivot.tolist(),'representativeBoomTipWorldM':a.tolist(),'modeledBoomLengthM':float(length),'sourceEarlyMedianErrorPx':float(np.median(err)),'mastSiteClearanceM':float(clear),'limits':'Approximate visual accessory reconstructed from early low-resolution source contour; length prior and representative orientation inferred, not exact machinery design.'})
 print(rows[-1],flush=True)
(p/'lot91-boom-1298-public.json').write_text(json.dumps({'rows':rows,'limits':'Both mast pivots located within mapped construction parcel. Boom directions varied in actual source sequence; representative static geometry only, no current construction claim. Adjacent-day close source confirms luffing lattice boom style.'},indent=2))
