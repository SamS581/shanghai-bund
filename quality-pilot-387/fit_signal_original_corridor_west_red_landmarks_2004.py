"""Triangulate separately identified source-only architectural landmarks.
Reject unstable points using leave-one-camera-out projection. No holdout photo
is used for fitting; exact image marks are private inputs."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
cams={c['row']:c for c in json.load(open(R/'original-corridor-west-reference-cameras-private.json'))}
M=json.load(open(R/'original-corridor-west-red-landmark-marks-private.json'))
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
def fit(obs):
    mats=[];rhs=[]
    for q,p in obs:
        rot=np.array(q['cameraFrame']);d=np.r_[(p-np.array(q['principal']))/q['focalPx'],1.]@rot;d/=np.linalg.norm(d)
        a=np.eye(3)-np.outer(d,d);mats.append(a);rhs.append(a@np.asarray(q['cameraLocalM']))
    x0=np.linalg.lstsq(np.vstack(mats),np.concatenate(rhs),rcond=None)[0]
    return least_squares(lambda x:np.concatenate([project(q,x)-p for q,p in obs]),x0,loss='soft_l1',f_scale=2.).x
def project(q,x):
    v=(x-np.asarray(q['cameraLocalM']))@np.asarray(q['cameraFrame']).T
    return np.asarray(q['principal'])+q['focalPx']*v[:2]/v[2]
results={}
for name,rows in M.items():
    obs=[(cams[int(i)],np.asarray(p)) for i,p in rows.items()]
    assert len(obs)>=4 and all(q['part']=='train' for q,p in obs)
    x=fit(obs);res=[float(np.linalg.norm(project(q,x)-p)) for q,p in obs];loo=[float(np.linalg.norm(project(q,fit(obs[:j]+obs[j+1:]))-p)) for j,(q,p) in enumerate(obs)]
    result=dict(world=(B@x).tolist(),fitPx=res,leaveOneOutPx=loo,median=float(np.median(loo)),selected=bool(np.median(loo)<=3 and max(loo)<=8))
    results[name]=result
    print(name,result,flush=True)
(R/'original-corridor-west-red-landmark-fit-private.json').write_text(json.dumps(results,indent=2))
