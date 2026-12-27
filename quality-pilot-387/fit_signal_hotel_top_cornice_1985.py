"""Actual projecting shaft cornice corner point triangulation using eight training
panoramas, independently of shaft vertical lines. Leave-one-camera-out
pixel validation; no reserve geometry fit."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');cams=json.load(open(O/'hotel-architecture-training-cameras-private.json'));grid=json.load(open(O/'hotel-roof-view-grid-private.json'));marks=json.load(open(O/'hotel-cornice-top-manual-marks-private.json'));out=[];result=[]
def proj(p,q):
 d=(p-np.array(q['centerMap']))@np.array(q['frame']).T;K=np.array(q['K']);return d[:2]/d[2]*K[0,0]+K[:2,2]
for k in range(4):
 M=np.zeros((3,3));b=np.zeros(3);rays=[]
 for i in marks:
  q=cams[i];g=grid[i];uv=np.array(g['origin'])+np.array(marks[i][k])/np.array(g['scale']);A=np.array(q['frame']);K=np.array(q['K']);C=np.array(q['centerMap']);d=np.array([(uv[0]-K[0,2])/K[0,0],(uv[1]-K[1,2])/K[1,1],1])@A;d/=np.linalg.norm(d);a=np.eye(3)-np.outer(d,d);M+=a;b+=a@C;rays.append((i,uv))
 p=np.linalg.solve(M,b);x=least_squares(lambda p:np.concatenate([proj(p,cams[i])-uv for i,uv in rays]),p,loss='soft_l1',f_scale=5.).x;errs=[np.linalg.norm(proj(x,cams[i])-uv)for i,uv in rays];loo=[]
 for i,uv in rays:
  z=least_squares(lambda p:np.concatenate([proj(p,cams[j])-v for j,v in rays if j!=i]),x,loss='soft_l1',f_scale=5.).x;loo.append(float(np.linalg.norm(proj(z,cams[i])-uv)))
 result.append(x.tolist());out.append({'corner':k,'sourceViews':len(rays),'reprojectionMedianPx':float(np.median(errs)),'leaveOneCameraOutMedianPx':float(np.median(loo)),'estimatedHeightM':float(x[1])});print(k,x,np.median(errs),np.median(loo))
(O/'hotel-cornice-top-corners-private.json').write_text(json.dumps({'fittedCorniceCornersMap':result},indent=2));(O/'hotel-cornice-top-corners-public.json').write_text(json.dumps({'limits':'Actual projecting shaft cornice corner point correspondences across eight training photographs. Manual approximate marks and leave-one-camera-out validation, no reserved camera fitted.','corners':out,'estimatedCorniceTopHeightMedianM':float(np.median(np.array(result)[:,1]))},indent=2))
