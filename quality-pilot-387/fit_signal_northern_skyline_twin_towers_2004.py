"""Fit two distinct upper masses over a mapped shared footprint.
Use source marked roof silhouettes, never extrude the entire podium to tower height.
Both training and reserved photo marks stored separately."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from scipy.spatial import Delaunay
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-missing-skyline-textured-candidates-private.json'));q=next(v for v in Q if v['publicOSMWay']==1561003242);P=np.array(q['baseWithoutClosingVertex']);center=P.mean(0);_,_,axis=np.linalg.svd(P-center,full_matrices=False);coords=(P-center)@axis.T;half=np.ptp(coords,axis=0)*.5
M=json.load(open(R/'northern-skyline-twin-roof-marks-private.json'));tr={int(i):v for i,v in M['train'].items()};rv={int(i):v for i,v in M['reserve'].items()}
def project(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None]
def polygon(p):
 x,y,h,w,d=p;xy=(np.array([[x-w/2,y-d/2],[x+w/2,y-d/2],[x+w/2,y+d/2],[x-w/2,y+d/2]])@axis)+center
 return xy,np.c_[xy[:,0],np.full(4,h),-xy[:,1]]
def pred(i,p):
 xy,V=polygon(p);v=project(i,V);return np.array([v[:,0].min(),v[:,0].max(),v[:,1].min()])
out=[]
for k in range(2):
 def residual(p,rows):
  return np.concatenate([pred(i,p)-v[k]for i,v in rows.items()])
 def cost(p):
  xy,V=polygon(p);uv=(xy-center)@axis.T;overflow=np.maximum(abs(uv)-half,0);return np.r_[residual(p,tr),overflow.ravel()*.25,(p[3]-27)/15,(p[4]-26)/15,(p[2]-q['height'])/20]
 lo=[-half[0],-half[1],80,12,10];hi=[half[0],half[1],155,45,43];sol=[]
 for aa in [-.5,.5]:
  for bb in [-.5,.5]:
   opt=least_squares(cost,[aa*half[0],bb*half[1],q['height'],26,25],bounds=(lo,hi),loss='soft_l1',f_scale=1.)
   sol.append(opt)
 opt=min(sol,key=lambda o:np.linalg.norm(o.fun));xy,V=polygon(opt.x);before=np.array([pred(i,opt.x)-v[k]for i,v in rv.items()]);contain=Delaunay(P).find_simplex(xy)>=0
 out.append(dict(tower=k,base=xy.tolist(),roof=V.tolist(),parameters=opt.x.tolist(),trainingMedianPx=float(np.median(abs(residual(opt.x,tr)))),reservedErrorsPx=before.tolist(),insideMapFootprintVertices=int(contain.sum()),limits='Separate reduced upper rectangular tower mass over public mapped podium; visible roof fit only; unseen rear shape and base elevation inferred.'))
 print(k,'train median',out[-1]['trainingMedianPx'],'reserve median',np.median(abs(before)),'max',abs(before).max(),'inside',contain.sum(), 'params',opt.x)
# Check two rectangles do not overlap materially in the shared podium frame.
a=np.array(out[0]['parameters']);b=np.array(out[1]['parameters']);intersection=np.maximum(0,np.minimum(a[:2]+a[3:]/2,b[:2]+b[3:]/2)-np.maximum(a[:2]-a[3:]/2,b[:2]-b[3:]/2));print('overlap',intersection.prod())
(R/'northern-skyline-twin-roof-fit-private.json').write_text(json.dumps(dict(towers=out,footprintOverlapM2=float(intersection.prod()),sharedMappedFootprint=P.tolist()),indent=2))
