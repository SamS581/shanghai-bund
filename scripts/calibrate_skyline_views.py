import numpy as np,json,math
from scipy.optimize import least_squares
from pathlib import Path
# Coordinates and heights from mapped landmarks and the previous source audit.
world=np.array([[817.2718,468,-218.8545],[1607.05286,492,347.28857],[1446.49533,632,462.26767],[817.2718,263,-218.8545],[817.2718,95,-218.8545]])
# x,z are approximate camera positions from mapped promenade and GPS latitude.
views=[
 ('day',(960,427),[9,1.68,-198.8],[[302,31],[541,192],[608,119],[297,167],[289,306]]),
 ('july1',(960,720),[8,1.68,-81.45],[[316,130],[620,282],[691,191],[314,272],[310,411]]),
 ('south11',(960,640),[57,1.68,225.6],[[274,62],[645,300],[741,188],[272,268],[270,466]]),
 ('south12',(960,640),[57,1.68,225.6],[[280,60],[651,305],[749,193],[277,269],[275,469]])
]
def camera(p,prior,size):
 yaw,pitch,roll,f,cx,cy,dx,dz=p;co=np.cos;si=np.sin;fr=np.array([-si(yaw)*co(pitch),si(pitch),-co(yaw)*co(pitch)]);r=np.array([co(yaw),0,-si(yaw)]);up=np.cross(r,fr);right=r*co(roll)+up*si(roll);u=up*co(roll)-r*si(roll)
 R=np.stack([right,-u,fr]);center=np.array(prior)+[dx,0,dz];K=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
 E=np.eye(4);E[:3,:3]=R;E[:3,3]=-R@center
 return E,K,center
meta=[]
for name,size,prior,obs in views[:2]:
 obs=np.array(obs);w,h=size;prior=np.array(prior)
 def residual(p):
  E,K,center=camera(p,prior,size);q=world@E[:3,:3].T+E[:3,3];xy=q@K.T;xy=xy[:,:2]/xy[:,2,None]
  return np.r_[(xy-obs).ravel(),p[-2]/4,p[-1]/4,(p[4]-w/2)/12,(p[5]-h/2)/12]
 init=[-1.8,.2,0,700,w/2,h/2,0,0]
 lo=[-2.5,-.2,-.10,300,w/2-50,h/2-80,-25,-50];hi=[-1.0,.8,.10,1800,w/2+50,h/2+80,25,50]
 fit=least_squares(residual,init,bounds=(lo,hi));E,K,center=camera(fit.x,prior,size);q=world@E[:3,:3].T+E[:3,3];xy=q@K.T;xy=xy[:,:2]/xy[:,2,None]
 err=np.linalg.norm(xy-obs,axis=1)
 meta.append({'name':name,'preview':size,'obs':obs.tolist(),'extrinsic':E.tolist(),'intrinsic':K.tolist(),'center':center.tolist(),'geo_depth':q[:,2].tolist(),'residual':err.tolist()})
 print(name,'center',center,'f',fit.x[3],'err',err,'world depth',q[:,2])
Path('stereo-input/skyline-calibration.json').write_text(json.dumps(meta,indent=2)+'\n')
