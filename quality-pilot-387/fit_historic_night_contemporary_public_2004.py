"""Approximate camera alignment of CC0 DvTor8303 night reference
(HSBC and Customs House, 2026), against existing physical landmark centers.
Public GPS/EXIF only. A reserved landmark check is required; no survey claim."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];md={str(x['id']):x for x in json.load(open(R/'northern-route-night-metadata-private.json'))['all']};cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));pairs=[]
for i,x in enumerate(cams):
 if str(x['id'])in md:
  q=md[str(x['id'])];g=q.get('computed_geometry',q.get('geometry'))['coordinates'];pairs.append((g,[C[i,0],-C[i,2]]))
G=np.array([p[0]for p in pairs]);X=np.array([p[1]for p in pairs]);center=G.mean(0);scale=np.array([111320*np.cos(center[1]*np.pi/180),111132]);O=np.median((G-center)*scale-X,axis=0)
c=np.r_[(np.array([121.494336,31.229792])-center)*scale-O,-1.2]
# Existing audited physical landmark centers; source marks from actual
# licensed public image at 1100px width (source not used for geometry creation).
audit=json.loads((R/'hsbc-customs-landmark-audit-private.json').read_text())
def bounds(name):return np.array(audit['landmark '+name]['bounds'])
def middle(name):return bounds(name).mean(0)
P={'clockSouth':middle('178407318 part 617 luminous dial south'),'clockEast':middle('178407318 part 617 luminous dial east'),'domeCanopy':middle('178407325 part 623 lantern projecting canopy'),'clockUpperCornice':middle('178407318 part 617 clock upper cap moulding'),'towerUpper':np.r_[middle('178407318 part 20')[:2],bounds('178407318 part 20')[1,2]]}

marks={'clockSouth':[277,190],'clockEast':[294,191],'domeCanopy':[157,204],'clockUpperCornice':[285,177],'towerUpper':[284,151]}
def camera(t):
 yaw,pitch,roll,f=t;y,p,r=np.deg2rad([yaw,pitch,roll]);F=np.array([np.sin(y)*np.cos(p),np.cos(y)*np.cos(p),np.sin(p)]);right=np.array([np.cos(y),-np.sin(y),0.]);up=np.cross(right,F);rr=right*np.cos(r)+up*np.sin(r);uu=up*np.cos(r)-right*np.sin(r);Q=np.column_stack([rr,uu,F])
 def proj(V):
  l=(V-c)@Q;return np.array([550,240])+l[...,:2]/l[...,2,None]*np.array([f,-f])
 return proj,Q
train=['clockSouth','clockEast','domeCanopy']
def res(t):
 proj,_=camera(t);return np.r_[[v for k in train for v in proj(P[k])-marks[k]],(t[3]-3600)/1000]
fit=least_squares(res,[-35,1,0,3600],bounds=([-65,-10,-12,900],[-10,15,12,6500]),loss='soft_l1',f_scale=3.)
proj,Q=camera(fit.x);err={k:(proj(P[k])-marks[k]).tolist()for k in P};out=dict(position=c.tolist(),frame=Q.tolist(),parameters=fit.x.tolist(),sourceResolution=[1100,480],landmarkRes=err,training=train,reserve=['clockUpperCornice','towerUpper'],limits='Approximate alignment against reconstructed geometry; the 2026 image is used only as visual evidence and no exact reconstruction or calibration is claimed.')
(R/'heritage-night-public-references/hsbc-customs-contemporary-fit-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
