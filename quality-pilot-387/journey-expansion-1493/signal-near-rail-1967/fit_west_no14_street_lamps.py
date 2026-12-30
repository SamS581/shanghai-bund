"""Training-only stationary light center triangulation; no invented photometry.
Existing source calibration and camera positions remain unchanged."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
C={q['row']:q for q in json.load((P/'west-no14-heritage-train-cameras-private.json').open())};M=json.load((P/'west-no14-street-lamp-train-marks-private.json').open());assert M['role']=='train'
def project(c,W):
 O=B@np.array(c['cameraLocalM']);v=(W-O)@np.array(c['nativeFrame']).T
 return np.array(c['principal'])+c['focal']*v[:2]/v[2]
out=[]
for name,marks in M['targets'].items():
 d=[];o=[]
 for k,m in marks.items():
  c=C[int(k)];assert c['role']=='train';o.append(B@np.array(c['cameraLocalM']));ray=np.array([(m[0]-c['principal'][0])/c['focal'],(m[1]-c['principal'][1])/c['focal'],1.])@np.array(c['nativeFrame']);d.append(ray/np.linalg.norm(ray))
 I=np.eye(3);A=np.array([I-np.outer(x,x)for x in d]);q0=np.linalg.lstsq(A.reshape(-1,3),np.array([a@b for a,b in zip(A,o)]).ravel(),rcond=None)[0]
 def res(q):return np.concatenate([(project(C[int(k)],q)-m)*650/C[int(k)]['focal']for k,m in marks.items()])
 q=least_squares(res,q0,loss='soft_l1',f_scale=2,max_nfev=100).x;e=np.linalg.norm(res(q).reshape(-1,2),axis=1)
 good=np.median(e)<=3 and np.percentile(e,90)<=6 and max(e)<=9
 out.append(dict(name=name,point=q.tolist(),median650=float(np.median(e)),p90650=float(np.percentile(e,90)),max650=float(max(e)),baselineM=float(max(np.linalg.norm(a-b)for a in o for b in o)),passTrain=bool(good)))
 print(name,np.round(q,2),np.round(e,2),good)
report=dict(lamps=out,heldGates={'median650Max':4,'p90650Max':7,'max650Max':9,'minIndependentViews':2},limits='Triangulated location of observed luminous centers only. No actual lamp construction, light output or exact intensity. Static fixture identity/ground and independent held check before native light proposal.')
(P/'west-no14-street-lamps-frozen-private.json').write_text(json.dumps(report,indent=2))
