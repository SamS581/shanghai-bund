"""Refine existing measured C fixture from five native-resolution source
zoom views and three wholly withheld photos. Compare actual previous
horizontal ray-hit location; no geometry changed by this fit."""
import numpy as np,json
from scipy.optimize import least_squares
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(x['row']):x for x in json.loads((R/'old-c-lamp-native-source-camera-private.json').read_text())};m=json.loads((R/'old-c-lamp-native-marks-private.json').read_text())
def project(P,i):
 q=cal[i];v=np.asarray(q['cameraFrame'])@(P-C[i]);return np.asarray(q['principal'])+q['focalPx']*v[:2]/v[2]
def ray(p,i):
 q=cal[i];v=np.asarray(q['cameraFrame']).T@np.r_[(np.asarray(p)-np.asarray(q['principal']))/q['focalPx'],1.];return v/np.linalg.norm(v)
P=[]
for kind in ['top','bottom']:
 A=[];B=[]
 for i,s in m['training'].items():
  i=int(i);v=ray(s[kind],i);M=np.eye(3)-np.outer(v,v);A.append(M);B.append(M@C[i])
 P.append(np.linalg.lstsq(np.sum(A,0),np.sum(B,0),rcond=None)[0])
x0=[(P[0][0]+P[1][0])/2,(P[0][2]+P[1][2])/2,P[0][1],P[1][1]]
def pts(x):return {'top':np.array([x[0],x[2],x[1]]),'bottom':np.array([x[0],x[3],x[1]])}
def res(x,part):
 q=pts(x);return np.concatenate([project(q[k],int(i))-np.asarray(s[k])for i,s in m[part].items()for k in ('top','bottom')])
f=least_squares(lambda x:res(x,'training'),x0,loss='soft_l1',f_scale=3.)
q=pts(f.x);r={k:np.linalg.norm(res(f.x,k).reshape(-1,2),axis=1).tolist()for k in ('training','reserve')};print('fit',q,'errors',r,flush=True)
d={'points':{k:v.tolist()for k,v in q.items()},'nativeResidualsPx':r};(R/'old-c-lamp-native-fit-private.json').write_text(json.dumps(d,indent=2))
a=json.loads((R/'east-water-near-lantern-ray-audit-private.json').read_text());z=np.array(next(p['point'] for p in a if p['label']=='forward shade'));prior=np.array([z[0],z[2],-z[1]]);dist=float(np.linalg.norm(prior[[0,2]]-q['top'][[0,2]]));pub={'trainingViews':len(m['training']),'reserveViews':len(m['reserve']),'trainingMedianNativePx':float(np.median(r['training'])),'reserveMedianNativePx':float(np.median(r['reserve'])),'reserveMaximumNativePx':float(np.max(r['reserve'])),'diffuserHeightM':float(q['top'][1]-q['bottom'][1]),'approximatePriorHorizontalDifferenceM':dist,'limits':'Existing physical shade position approximate from actual ray hit. New native source fit, receiver support and entire fixture/pier topology must be verified before moving; not measured photometry.'};print(pub);(R/'old-c-lamp-native-fit-public.json').write_text(json.dumps(pub,indent=2))
