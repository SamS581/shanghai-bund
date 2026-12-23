"""Fit an approximate pinhole camera to manually marked Pudong landmark points.
Requires numpy and scipy. This is a calibration fit, not independent accuracy validation.
"""
import json,math,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
d=json.loads(Path('data/bund-osm.json').read_text())
pts={b['id']:np.mean(b['ring'],axis=0) for b in d['east']}
lat0,lon0=d['origin'];mx=111320*math.cos(math.radians(lat0))
pearl=[(121.4947166667-lon0)*mx,(lat0-31.2416694444)*111125]
origin=np.array([(121.486131-lon0)*mx,1.68,(lat0-31.241489)*111125])
world=np.array([[pearl[0],468,pearl[1]],[pts['10691100'][0],492,pts['10691100'][1]],[pts['165792123'][0],632,pts['165792123'][1]],[pearl[0],263,pearl[1]],[pearl[0],95,pearl[1]]])
img=np.array([[302,31],[541,192],[608,119],[297,165],[292,303]]) # approximate 960 x 427 pixels
def project(params,p):
    yaw,pitch,roll,f=params;cos=np.cos;sin=np.sin
    forward=np.array([-sin(yaw)*cos(pitch),sin(pitch),-cos(yaw)*cos(pitch)])
    right=np.array([cos(yaw),0,-sin(yaw)]);up=np.cross(right,forward)
    r=right*cos(roll)+up*sin(roll);u=up*cos(roll)-right*sin(roll);v=p-origin
    return np.stack([480+f*(v@r)/(v@forward),213.5-f*(v@u)/(v@forward)],axis=-1)
fit=least_squares(lambda p:(project(p,world)-img).ravel(),[-1.75,.23,0,620],bounds=([-2.2,-.3,-.1,350],[-1.2,.7,.1,1000]))
print('yaw, pitch, roll (rad), focal in px:',fit.x)
print('vertical FOV:',2*np.degrees(np.arctan(213.5/fit.x[3])))
print('Fitted anchor RMSE in pixels:',np.sqrt(np.mean(np.sum((project(fit.x,world)-img)**2,axis=1))))
print('Predicted coordinates:',project(fit.x,world))
