"""Geometry-only alignment audit of existing landmark tower silhouettes.
Fit manually correlated source-only training pixels; reserve 62/70 untouched.
"""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
O=Path(__file__).resolve().parent;J=O.parent
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
f=np.array([-25.,-2.,5.]);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
W,H,F=900,600,600
def project(i,p):
 q=np.asarray(p)-C[i];de=q@f
 return np.stack([449.5+600*(q@r)/de,299.5-600*(q@u)/de],axis=-1)
def ray(xy):d=f+(xy[0]-449.5)/600*r+(299.5-xy[1])/600*u;return d/np.linalg.norm(d)
def tri(obs):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,xy in obs.items():
  d=ray(xy);m=np.eye(3)-np.outer(d,d);A+=m;b+=m@C[i]
 p0=np.linalg.solve(A,b)
 res=least_squares(lambda p:np.concatenate([project(i,p)-v for i,v in obs.items()]),p0,loss='soft_l1',f_scale=1.5)
 return res.x
# Hand-picked clear roof eave corners on Waldorf, drum base and shaft shoulders on Bund Center.
# Union left eave corner at roof; vertical corner and right silhouette robustly estimated by projected vertical lines instead.
obs={
'Waldorf_left_eave':{63:[648.5,74],65:[671.0,75],67:[689.0,80],69:[699.8,82],62:[629.5,77],70:[704.5,87]},
'Waldorf_near_eave':{63:[683.0,50.5],65:[705.8,51.7],67:[725.9,57.0],69:[736.3,63.1],62:[665.0,52.7],70:[738.7,69.0]},
'Waldorf_right_eave':{63:[777.8,56.0],65:[802.4,57.8],67:[818.8,61.5],69:[832.0,66.5],62:[757.4,57.7],70:[833.8,72.5]},
'Union_left_top':{63:[582.5,18.0],65:[601.4,17.0],67:[617.6,16.9],69:[628.0,17.0],62:[567.4,17.5],70:[631.6,33.4]},
'Bund_center_left_shoulder':{63:[497.4,52.0],65:[510.0,51.8],67:[517.5,54.0],69:[523.3,55.4],62:[491.1,52.2],70:[527.8,59.0]},
'Bund_center_right_shoulder':{63:[561.9,45.5],65:[575.5,45.1],67:[583.6,45.6],69:[588.1,47.9],62:[554.0,46.4],70:[592.0,52.0]},
}
# Vertical visible Union shaft boundaries: two independent points on each same physical corner.
lines={
'Union_left_shaft':{63:[[582.5,20],[578.3,200]],65:[[601.4,20],[596.4,186]],67:[[617.6,20],[613.5,110]],69:[[628,20],[624.8,115]],62:[[567.4,20],[564.8,185]],70:[[631.6,34],[628.8,136]]},
'Union_near_shaft':{63:[[608.4,31],[603.8,187]],65:[[628,35],[623,191]],67:[[646,34],[641,109]],69:[[657,34],[652,107]],62:[[591.7,28],[586.1,180]],70:[[661,42],[655.7,122]]},
'Union_right_shaft':{63:[[690.4,20],[689.0,51]],65:[[710.5,20],[709.6,51]],67:[[728,20],[727.5,56]],69:[[737.5,20],[736.8,63]],62:[[672.4,20],[671.6,53]],70:[[739.8,38],[739,67]]}
}
tr=[63,65,67,69];rs=[62,70]
def fit_edge(d):
 # Backproject each image line as a plane through camera; solve horizontal XZ minimizing horizontal point-to-ray-line in plane.
 A=[];b=[]
 for i,l in d.items():
  n=np.cross(ray(l[0]),ray(l[1]));n/=np.linalg.norm(n)
  # vertical ideal projection image line implies plane normal approximately horizontal; remove uncertain small tilt.
  h=n[[0,2]];h/=np.linalg.norm(h);A.append(h);b.append(h@C[i,[0,2]])
 return np.linalg.lstsq(A,b,rcond=None)[0]
def edge_err(i,xz,l):
 p=np.array([[xz[0],15,xz[1]],[xz[0],120,xz[1]]]);z=project(i,p);d=z[1]-z[0]
 return [float(abs(np.cross(d,np.array(q)-z[0]))/np.linalg.norm(d))for q in l]
out={}
for k,o in obs.items():
 train={i:o[i]for i in tr};p=tri(train);rr={i:float(np.linalg.norm(project(i,p)-o[i]))for i in o}
 loo=[tri({i:o[i]for i in tr if i!=j})for j in tr]
 out[k]={'pointXYZlocal':p.tolist(),'trainMedianPx':float(np.median([rr[i]for i in tr])),'reserveMedianPx':float(np.median([rr[i]for i in rs])),'byCameraPx':rr,'leaveOneTrainCameraPointSpreadM':float(max(np.linalg.norm(p-x)for x in loo))}
 print(k,out[k])
for k,o in lines.items():
 p=fit_edge({i:o[i]for i in tr});rr={i:edge_err(i,p,o[i])for i in o}
 loo=[fit_edge({i:o[i]for i in tr if i!=j})for j in tr]
 out[k]={'positionXZ':p.tolist(),'trainMedianPx':float(np.median([x for i in tr for x in rr[i]])),'reserveMedianPx':float(np.median([x for i in rs for x in rr[i]])),'byCameraPx':rr,'leaveOneTrainCameraSpreadM':float(max(np.linalg.norm(p-x)for x in loo))}
 print(k,out[k])
out['identityCorrection']='Legacy Waldorf_* eave labels identify actual Gaodeng Financial Building OSM 378107238; see gaodeng-envelope-public.json.'
(O/'triangulated-landmarks-public.json').write_text(json.dumps(out,indent=2));(O/'manual-feature-observations-private.json').write_text(json.dumps({'points':obs,'lines':lines},indent=2))
