"""Estimate independent 2025 photo pose from existing landmark geometry.
Ernest Jourdier, CC BY 4.0, used only for evaluation, not source material.
No public GPS supplied, so camera position and nominal lens are fitted."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=R/'heritage-night-public-references';a=json.load(open(R/'hsbc-customs-landmark-audit-private.json'))
def bounds(n):return np.array(a['landmark '+n]['bounds'])
def mid(n):return bounds(n).mean(0)
points={'clockSouth':mid('178407318 part 617 luminous dial south'),'clockEast':mid('178407318 part 617 luminous dial east'),'domeCanopy':mid('178407325 part 623 lantern projecting canopy'),'clockUpperCornice':mid('178407318 part 617 clock upper cap moulding'),'towerUpper':np.r_[mid('178407318 part 20')[:2],bounds('178407318 part 20')[1,2]],'shaftCornice':mid('178407318 part 617 shaft projecting cornice'),'clockSill':mid('178407318 part 617 clock sill')}
marks={'clockSouth':[191,286],'clockEast':[216,287],'domeCanopy':[18,300],'clockUpperCornice':[198,263],'towerUpper':[198,225],'shaftCornice':[198,310],'clockSill':[198,303]}
train=['clockSouth','clockEast','domeCanopy','clockUpperCornice','towerUpper'];reserve=['shaftCornice','clockSill']
def camera(t):
 c=t[:3];yaw,pitch,roll,f=t[3:];y,p,r=np.deg2rad([yaw,pitch,roll]);F=np.array([np.sin(y)*np.cos(p),np.cos(y)*np.cos(p),np.sin(p)]);right=np.array([np.cos(y),-np.sin(y),0.]);up=np.cross(right,F);rr=right*np.cos(r)+up*np.sin(r);uu=up*np.cos(r)-right*np.sin(r);Q=np.column_stack([rr,uu,F])
 def proj(V):
  l=(V-c)@Q;return np.array([550,366.5])+l[...,:2]/l[...,2,None]*np.array([f,-f])
 return proj,Q
def res(t):
 proj,_=camera(t);return np.r_[[v for k in train for v in proj(points[k])-marks[k]],(t[6]-2292)/600,(t[2]+1.2)/5]
results=[]
for start in ([160,-480,-1.2,-23,8,0,2292],[200,-550,-1.2,-20,8,0,2292],[120,-440,-1.2,-15,8,0,2292]):
 fit=least_squares(res,start,bounds=([-50,-900,-8,-65,-10,-15,1100],[450,-220,15,20,25,15,3800]),loss='soft_l1',f_scale=3.)
 results.append(fit)
fit=min(results,key=lambda a:a.cost);proj,Q=camera(fit.x);err={k:(proj(points[k])-marks[k]).tolist()for k in points};out=dict(position=fit.x[:3].tolist(),frame=Q.tolist(),parameters=fit.x[3:].tolist(),sourceResolution=[1100,733],landmarkRes=err,training=train,reserve=reserve,limits='Independent 2025 photo pose inferred from the modeled landmarks and nominal 75mm-equivalent focal information. Unknown GPS, not a survey calibration.')
(P/'hsbc-customs-independent-2025-fit-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
