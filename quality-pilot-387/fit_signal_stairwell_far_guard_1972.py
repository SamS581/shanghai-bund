"""Triangulate actual far railing support points from three training cameras
to constrain the platform geometry independently of the near crest. Manual
post correspondence may be ambiguous; flag residuals and do not select
measurements that fail multi-view agreement. Whole photo reserves excluded."""
import json,numpy as np
from pathlib import Path
O=Path('journey-expansion-1493/signal-near-rail-1967');f=json.load(open(O/'wall-detail-camera-frames-private.json'))
obs={
67:{'top':[[366.9,188.4],[424.8,193.6],[486.3,199.5],[554.2,206.5],[629.2,214.1]],'foot':[[380.3,211.2],[432.5,218.2],[491,224.7],[552.5,231.7],[622.7,238.7]]},
68:{'top':[[418.4,188.7],[460,197.1],[514.7,207.1],[572.1,220.8],[640.5,233.9]],'foot':[[430.5,211.8],[472.6,219.2],[522.1,230.8],[576.8,243.4],[641.1,255.0]]},
69:{'top':[[383.3,186.5],[408.1,193.6],[450.1,207.8],[493.7,221.5],[531.2,232.6]],'foot':[[395.4,209.8],[419.3,216.4],[461.8,228.0],[504.9,242.3],[540.3,254.4]]}}
def ray(i,p):
 q=f[str(i)];r=np.array([p[0]*2-q['W']/2,p[1]*2-q['H']/2,q['F']])@np.array(q['frame']);r/=np.linalg.norm(r);return np.array(q['C']),r
def project(i,p):
 q=f[str(i)];r=np.array(q['frame'])@(p-np.array(q['C']));return (r[:2]/r[2]*q['F']+[q['W']/2,q['H']/2])*.5
pts={};errors={}
for part in ['top','foot']:
 data=[];err=[]
 for k in range(5):
  mats=[];rhs=[]
  for i in obs:
   C,r=ray(i,obs[i][part][k]);A=np.eye(3)-np.outer(r,r);mats.append(A);rhs.append(A@C)
  X=np.linalg.solve(sum(mats),sum(rhs));e=[float(np.linalg.norm(project(i,X)-obs[i][part][k]))for i in obs];data.append(X);err.append(e)
  print(part,k,np.round(X,3),np.round(e,2),flush=True)
 pts[part]=np.array(data);errors[part]=np.array(err)
F=pts['foot'];T=pts['top'];h=T[:,1]-F[:,1];interval=np.linalg.norm(np.diff(F,axis=0),axis=1)
near=np.load(O/'stairwall-guard-post-triangulated-private.npz')['foot'];c=near[:5].mean(0);axis=np.mean(np.diff(near,axis=0),axis=0);axis[1]=0;axis/=np.linalg.norm(axis);n=np.array([axis[2],0,-axis[0]])
side=(F-c)@n;along=(F-c)@axis;ok=(errors['foot'].max(1)<5)&(errors['top'].max(1)<5)&(h>.45)&(h<1.4)&(side>1)&(side<9)
rep={'trainingRows':list(obs),'postHeightsM':h.tolist(),'farFootSideM':side.tolist(),'farFootAlongM':along.tolist(),'farFootElevationsM':F[:,1].tolist(),'postIntervalsM':interval.tolist(),'topMedianReprojectionPx':float(np.median(errors['top'])),'footMedianReprojectionPx':float(np.median(errors['foot'])),'qualifiedPosts':np.flatnonzero(ok).tolist(),'limits':'Manual three-view candidate; if few qualified posts, no actual platform fitted. Curb top foot elevations distinct from walkway plane.'}
print(rep);(O/'stairwell-far-guard-fit-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(O/'stairwell-far-guard-fit-private.npz',top=T,foot=F,qualified=ok)
