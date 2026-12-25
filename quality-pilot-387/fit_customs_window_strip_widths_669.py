"""Measure actual dark window-strip widths in the independently fitted main
facade plane, using three unoccluded training photos. Width is an apparent
opening measurement; window glass recess depth has not been measured."""
import numpy as np,json
from pathlib import Path
p=Path('quality-pilot-387/customs-front-661');r=json.load(open(p/'window-axes-662-private.json'));m=json.load(open(p/'main-facade-663-report-private.json'));M={int(q['key'].split('-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)])
# Two edges at roughly the same interior height of each tall strip; no holdout.
obs={20:[(625,635,705),(659,669,705),(681,690,705),(704,714,705),(728,739,705),(754,766,705),(787,801,705)],195:[(654,662,704),(690,699,704),(713,722,704),(733,743,704),(753,763,704),(772,781,704),(805,813,704)],220:[(672,679,708),(699,705,708),(715,721,708),(730,737,708),(746,752,708),(760,767,708),(786,792,708)]}
def world(k,u,v):
 s=M[k];Q=np.array(s['cameraWorldM']);R=np.array(s['rotationWorldToCamera']);fx,fy,cx,cy=s['intrinsicsNormalized'];W,H=s['imageSize'];D=np.array([(u/W-cx)/fx,(v/H-cy)/fy,1.])@R;t=((C-Q[[0,2]])@E)/(D[[0,2]]@E);X=Q+t*D;return float((X[[0,2]]-C)@N)
rows=[]
for k,v in obs.items():
 for j,(u,U,y) in enumerate(v):
  x,X=world(k,u,y),world(k,U,y);rows.append(dict(camera=k,strip=j,widthM=abs(X-x),centerAlongM=(x+X)/2))
values=[q['widthM'] for q in rows];med=float(np.median(values));by=[float(np.median([q['widthM'] for q in rows if q['strip']==j])) for j in range(7)]
loo=[]
for k in obs:loo.append(float(np.median([q['widthM'] for q in rows if q['camera']!=k])))
rep={'medianOpeningWidthM':med,'perStripWidthsM':by,'leaveOneCameraOutMedianWidthsM':loo,'rows':rows,'limits':'Apparent interior dark opening width; perspective and manual edge ambiguity. Recess depth not measured. The cross-supported whole-wall atlas preserves actual visual trim.'}
(p/'window-strip-widths-669-private.json').write_text(json.dumps(rep,indent=2));print(rep)
