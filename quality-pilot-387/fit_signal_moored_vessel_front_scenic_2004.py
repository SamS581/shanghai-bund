"""Visual-only multi-view source landmark fit of the observed moored vessel.
No design or operation of marine systems. Test static landmark hypothesis
against withheld cameras; reject if motion / calibration disagreement."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'moored-vessel-south-native-source-camera-private.json'))};m={int(k):v for k,v in json.load(open(R/'moored-vessel-south-manual-marks-private.json')).items()};tr=[i for i in m if cs[i]['part']=='training'];rv=[i for i in m if cs[i]['part']=='reserve']
def project(i,p):
 c=cs[i];v=(p-C[i])@np.array(c['cameraFrame']).T;return np.array(c['principal'])+c['focalPx']*v[:2]/v[2]
out={}
for k in next(iter(m.values())):
 M=[];b=[]
 for i in tr:
  c=cs[i];p=np.r_[(np.array(m[i][k])-c['principal'])/c['focalPx'],1.];ray=np.asarray(c['cameraFrame']).T@p;ray/=np.linalg.norm(ray);a=np.eye(3)-np.outer(ray,ray);M.extend(a);b.extend(a@C[i])
 x=np.linalg.lstsq(M,b,rcond=None)[0];r=least_squares(lambda p:np.concatenate([project(i,p)-m[i][k]for i in tr]),x,loss='soft_l1',f_scale=3.0);T={i:float(np.linalg.norm(project(i,r.x)-m[i][k]))for i in tr};V={i:float(np.linalg.norm(project(i,r.x)-m[i][k]))for i in rv};o=dict(point=r.x.tolist(),train=T,reserve=V,trainMedian=float(np.median(list(T.values()))),reserveMedian=float(np.median(list(V.values()))));out[k]=o;print(k,np.round(r.x,2),o['trainMedian'],o['reserveMedian'],V,flush=True)
(R/'moored-vessel-south-front-landmark-fit-private.json').write_text(json.dumps(out,indent=2))
