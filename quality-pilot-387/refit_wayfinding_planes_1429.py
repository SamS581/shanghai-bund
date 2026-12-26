"""Triangulate actual top-left/right endpoints of the three visually
identified directory panels. Fit only TRAIN-role fit-camera source
points, separate TRAIN geometry-reserve corner validation. Determine
vertical facade plane using gravity and top edge. Bottom and depth
remain inferred where people obscure the real base. No whole-photo
appearance reserve colors/read. Refit adds visible longer-baseline training view and corrects a training top-lip pick; no reserve pick changed. Exact manual picks remain local.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387/wayfinding-1425');Q={q['case']:q for q in json.load(open(p/'cases-1425-private.json'))};out=p/'planes-1429';out.mkdir(exist_ok=True)
# Manual coordinates on exact calibrated 768 perspective source crops;
# all locations visible, reserve cases excluded from triangulation.
# Source fit-view lower illuminated motif/edge only, to estimate observed
# vertical extent on the reconstructed plane. Bottom body inferred beyond
# its lowest visible graphic unless actual source exposes the complete base.
marks=json.load(open(p/'corner-marks-1429-private.json'));picks={int(k):v for k,v in marks['picks'].items()};bottom={int(k):v for k,v in marks['bottom'].items()}
G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open('quality-pilot-387/physical-walk-envelope-500.json'))['samples'])
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def get(j,k):return Q[f'panel-{j:02d}-{k}']
def ray(q,uv):return np.r_[(np.asarray(uv)+.5-384)/q['focalPx'],1.]@np.asarray(q['RworldToCamera'])
def proj(q,P):
 v=(np.asarray(P)-q['cameraWorldM'])@np.asarray(q['RworldToCamera']).T;return v[...,:2]/v[...,2:]*q['focalPx']+383.5
def triangulate(j,obs,which):
 A=np.zeros((3,3));b=np.zeros(3)
 for k,uv in obs.items():
  q=get(j,k)
  if q['cameraRole']!='fit':continue
  r=ray(q,uv[which]);r/=np.linalg.norm(r);N=np.eye(3)-np.outer(r,r);A+=N;b+=N@q['cameraWorldM']
 return np.linalg.solve(A,b)
rows=[];private=[];proof=Image.new('RGB',(4*384,3*410),'#222');g=ImageDraw.Draw(proof)
for i,(j,obs) in enumerate(picks.items()):
 L,R=[triangulate(j,obs,k) for k in [0,1]];S=(L+R)*.5;T=R-L;T[1]=0;W=np.linalg.norm(T);T/=W;y=S[1];L=S-T*W/2;R=S+T*W/2
 # parameter fit enforces a horizontal top, common width. Robust against
 # slightly ambiguous outer trim pixel marks.
 th=np.arctan2(T[2],T[0])
 def endpoints(a):
  c=a[:3];u=np.array([np.cos(a[3]),0,np.sin(a[3])]);return np.array([c-u*a[4]/2,c+u*a[4]/2])
 def error(a):
  v=endpoints(a);return np.concatenate([(proj(get(j,k),v)-np.asarray(uv)).ravel() for k,uv in obs.items() if get(j,k)['cameraRole']=='fit'])
 sol=least_squares(error,np.r_[S,th,W],loss='soft_l1',f_scale=3.,max_nfev=100);L,R=endpoints(sol.x);S=(L+R)*.5;W=np.linalg.norm(R-L);T=(R-L)/W;N=np.cross(T,[0,1,0]);N/=np.linalg.norm(N)
 # Orient towards source promenade cameras.
 if (np.mean([np.asarray(get(j,k)['cameraWorldM'])-S for k in obs],0)@N)<0:N=-N
 fit=[];reserve=[];results=[]
 for k,uv in obs.items():
  q=get(j,k);e=np.linalg.norm(proj(q,[L,R])-np.asarray(uv),axis=1);(fit if q['cameraRole']=='fit' else reserve).extend(e.tolist());results.append({'case':k,'role':q['cameraRole'],'pixelResiduals':e.tolist()})
 low=[]
 for k,uv in bottom[j].items():
  q=get(j,k);assert q['cameraRole']=='fit';C=np.array(q['cameraWorldM']);r=ray(q,uv);P=C+r*((S-C)@N)/(r@N);low.append(float(S[1]-P[1]))
 visible=float(np.median(low));g0=float(gy(S[0],S[2]));rel=float(S[1]-g0);height=float(np.clip(max(visible+.08,min(rel,visible+.30)),1.4,3.0));clear=float(np.interp(S[2],E[:,0],E[:,1]+E[:,2])-S[0]);qual=bool(.3<W<1.2 and 1.3<visible<3.2 and np.median(fit)<5.0 and max(fit)<10 and np.median(reserve)<8.0 and max(reserve)<14 and clear>1.)
 pts=np.array([L,R,R-[0,height,0],L-[0,height,0]])
 row={'candidateAxis':j,'fitCameras':sum(get(j,k)['cameraRole']=='fit' for k in obs),'geometryReserveCameras':sum(get(j,k)['cameraRole']=='geometry-reserve' for k in obs),'topWidthM':float(W),'observedVisibleHeightM':visible,'estimatedFullHeightM':height,'priorPromenadeGroundDifferenceM':rel,'horizontalEnvelopeClearanceM':clear,'fitMedianPx':float(np.median(fit)),'fitMaxPx':float(max(fit)),'reserveMedianPx':float(np.median(reserve)),'reserveMaxPx':float(max(reserve)),'qualifiedTopPlane':qual,'cameraResiduals':results};rows.append(row);private.append({**row,'cornersWorldM':pts.tolist(),'normalWorld':N.tolist(),'sourcePicks':obs,'sourceLowestVisibleMarks':bottom[j]})
 print(row,flush=True)
 for k in obs:
  q=get(j,k);im=Image.open(p/(q['case']+'-private.jpg')).convert('RGB');d=ImageDraw.Draw(im);uv=proj(q,pts);d.line([tuple(v) for v in np.r_[uv,uv[:1]]],fill='#60e19c' if qual else '#faac71',width=3)
  for a,b in obs[k]:d.ellipse((a-5,b-5,a+5,b+5),outline='yellow',width=2)
  im.save(out/(q['case']+'-plane-private.jpg'),quality=93)
 chosen=[k for k in obs if get(j,k)['cameraRole']=='fit'][:2]+[k for k in obs if get(j,k)['cameraRole']=='geometry-reserve'][:2]
 for t,k in enumerate(chosen):
  q=get(j,k);im=Image.open(out/(q['case']+'-plane-private.jpg'));im.thumbnail((384,384));proof.paste(im,(t*384,i*410));g.text((t*384+4,i*410+387),f"Panel {j} | {q['cameraRole']} {k} | {'qualified' if qual else 'unqualified'}",fill='white')
(out/'wayfinding-planes-1429-private.json').write_text(json.dumps(private,indent=2));(out/'wayfinding-planes-1429-public.json').write_text(json.dumps({'rows':rows,'qualifiedPanels':sum(q['qualifiedTopPlane'] for q in rows),'limits':'Actual top endpoints triangulated from multiple distinct original training viewpoints; horizontal top and vertical rectangular plane fit. Lower graphic height measured from visible source plane intersections; complete lower base/depth inferred and must be checked. Reserve test independent of fit; no new scene geometry.'},indent=2));proof.save(out/'wayfinding-planes-1429-private.jpg',quality=93)
