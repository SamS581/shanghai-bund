"""July 2026 independent photo, fit camera on 3 tower tips only.
Other marks are held out of the camera fit. Requires numpy/scipy.
No image is distributed: source and coordinate selection are documented.
"""
import json, math, numpy as np
from scipy.optimize import least_squares
from pathlib import Path
d = json.loads(Path('data/bund-osm.json').read_text())
pts={b['id']:np.mean(b['ring'],axis=0) for b in d['east']}
lat0,lon0=d['origin'];mx=111320*math.cos(math.radians(lat0))
pearl=[(121.4947166667-lon0)*mx,(lat0-31.2416694444)*111125]
origin=np.array([(121.486380-lon0)*mx,1.68,(lat0-31.240433)*111125])
world=np.array([[pearl[0],468,pearl[1]],[pts['10691100'][0],492,pts['10691100'][1]],[pts['165792123'][0],632,pts['165792123'][1]],[pearl[0],263,pearl[1]],[pearl[0],95,pearl[1]]])
# Manually identified pixel observations on 960x720 resized original.
img=np.array([[316,130],[620,282],[691,191],[314,272],[310,411]])
def project(params,p):
    yaw,pitch,roll,f=params;cos=np.cos;sin=np.sin
    forward=np.array([-sin(yaw)*cos(pitch),sin(pitch),-cos(yaw)*cos(pitch)])
    right=np.array([cos(yaw),0,-sin(yaw)]);up=np.cross(right,forward)
    r=right*cos(roll)+up*sin(roll);u=up*cos(roll)-right*sin(roll);v=p-origin
    return np.stack([480+f*(v@r)/(v@forward),360-f*(v@u)/(v@forward)],axis=-1)
# Restrict roll to +/-0.03 rad based on near-level skyline framing. This is an
# explicit camera prior, not an independently measured IMU constraint.
fit=least_squares(lambda p:(project(p,world[:3])-img[:3]).ravel(),[-1.8,.17,0,720],bounds=([-2.3,-.3,-.03,350],[-1.1,.7,.03,1300]))
pred=project(fit.x,world)
err=np.linalg.norm(pred-img,axis=1)
view=dict(position=origin.tolist(),yaw=fit.x[0],pitch=fit.x[1],roll=fit.x[2],fov=2*math.degrees(math.atan(360/fit.x[3])),width=960,height=720)
print(json.dumps(dict(camera=view,observed=img.tolist(),predicted=pred.round(2).tolist(),errors=err.round(2).tolist(),calibration_rmse=float(np.sqrt(np.mean(err[:3]**2))),held_out_rmse=float(np.sqrt(np.mean(err[3:]**2)))),indent=2))
