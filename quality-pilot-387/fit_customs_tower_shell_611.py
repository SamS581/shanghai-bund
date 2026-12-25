"""Measure actual historic clock housing corners from multiple original
panoramas; fit one rectangular vertical housing to north and south views.
Manual tracks are training measurements only; robustly reject inconsistent
tracks and report leave-one-view residual. No heldout color or rays used."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
p=Path('quality-pilot-387')
N=json.load(open(p/'customs-north-clock-598/manifest.json'))['sources'];S=json.load(open(p/'customs-south-clock-592/manifest.json'))['sources']
D={('n',int(q['key'].replace('view-',''))):q for q in N};D.update({('s',int(q['key'].replace('view-',''))):q for q in S})
# Pixels from 1200 native perspective crops. SE corner central in south view;
# ESE end east face's opposite visible corner; SW upper far south face.
# Track inside housing face immediately beneath overhanging cornice; lower
# just above moulded sill. Manual picks approximate to 1-3 px.
tracks={
 'NE-upper':('n',{-20:(607,567),0:(609,566),30:(615,564.5),55:(627,558)}),
 'NE-lower':('n',{-20:(607,607.5),0:(608.5,607.5),30:(615,609),55:(627,609.5)}),
 'SE-upper':('s',{155:(592,555),175:(593.3,559.5),205:(596.7,563.3),235:(597,566.7),265:(597,571.7),285:(597,574.3)}),
 'SE-lower':('s',{155:(589.3,615),175:(592.3,611.3),205:(597.3,609.7),235:(597.7,608),265:(597,606.3),285:(597,605)}),
 'SW-upper':('s',{155:(563.3,573),175:(561.3,576),205:(564,576),235:(566.7,577.3),265:(570,579),285:(573,580.3)}),
 'NW-upper':('n',{-20:(637,571),0:(643,570.5),30:(648,573),55:(649,577)}),
 'SE-upper-other':('n',{-20:(585,576),0:(583,576),30:(575,573.5),55:(571,573)}),
 'NE-upper-other':('s',{155:(637.7,570.3),175:(634.3,571.3),205:(625,574),235:(618.3,578),265:(615.7,579),285:(613,582.7)})
}
# Resolve direct ray coordinates with correct common camera convention.
def px(X,q):
 C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);w,h=q['imageSize'];fx,fy,cx,cy=q['intrinsicsNormalized'];v=R@(X-C);return np.array([w*(v[0]/v[2]*fx+cx),h*(v[1]/v[2]*fy+cy)])
def ray(q,uv):
 C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);w,h=q['imageSize'];fx,fy,cx,cy=q['intrinsicsNormalized'];v=R.T@[(uv[0]/w-cx)/fx,(uv[1]/h-cy)/fy,1.];return C,v/np.linalg.norm(v)
def tri(obs):
 C,V=zip(*(ray(q,u) for q,u in obs));C=np.array(C);V=np.array(V);M=np.eye(3)-V[:,:,None]*V[:,None,:];return np.linalg.solve(M.sum(0),(M@C[:,:,None]).sum(0).ravel())
obs={}
for k,(side,rr) in tracks.items():
 oo=[(D[side,z],np.array(u)) for z,u in rr.items()];X=tri(oo);r=least_squares(lambda a:np.concatenate([px(a,q)-u for q,u in oo]),X,loss='soft_l1',f_scale=2).x;e=np.array([np.linalg.norm(px(r,q)-u) for q,u in oo]);obs[k]={'xyz':r.tolist(),'medianErrorPx':float(np.median(e)),'maxErrorPx':float(e.max()),'observations':rr,'viewSide':side}
# Integrate the counterpart views with explicit robust fit. Keep independent
# view labels for whole-source holdout by training split; no source photo used
# here beyond pixel observations. Building is assumed upright and rectangular.
keys={'NE-upper':(1,1,1),'NE-lower':(1,1,0),'SE-upper':(1,-1,1),'SE-lower':(1,-1,0),'SW-upper':(-1,-1,1),'NW-upper':(-1,1,1),'SE-upper-other':(1,-1,1),'NE-upper-other':(1,1,1)}
rows=[]
for k,(side,rr) in tracks.items():
 for z,u in rr.items():rows.append((k,side,z,D[side,z],np.array(u)))
def atoms(a):
 cx,cz,ang,he,hn,bot,top=a;ang=np.deg2rad(ang);E=np.array([np.cos(ang),0,np.sin(ang)]);N=np.array([np.sin(ang),0,-np.cos(ang)]);return np.array([cx,0,cz]),E,N,he,hn,bot,top
def xyz(a,k):
 C,E,N,he,hn,bot,top=atoms(a);e,n,t=keys[k];return C+E*(he*e)+N*(hn*n)+[0,top if t else bot,0]
def residual(a,rows):
 return np.concatenate([px(xyz(a,k),q)-u for k,sd,z,q,u in rows])
a0=[-59.5,114.9,-10.,4.1,4.1,50.,58.]
bounds=([-64,110,-24,2.6,2.6,46,54],[-55,119,5,6.5,6.5,53,63])
fit=least_squares(lambda a:residual(a,rows),a0,bounds=bounds,loss='soft_l1',f_scale=3,max_nfev=400);a=fit.x
err=np.linalg.norm(residual(a,rows).reshape(-1,2),axis=1)
# Leave one camera (not one corresponding point) out.
loo=[]
for sd,z in sorted(set((sd,z) for _,sd,z,_,_ in rows)):
 tr=[r for r in rows if (r[1],r[2])!=(sd,z)];te=[r for r in rows if (r[1],r[2])==(sd,z)]
 b=least_squares(lambda a:residual(a,tr),a,bounds=bounds,loss='soft_l1',f_scale=3,max_nfev=200).x
 v=np.linalg.norm(residual(b,te).reshape(-1,2),axis=1);loo.extend(v.tolist())
report={'tracks':obs,'fit':{'centerXZ':a[:2].tolist(),'orientationEastDeg':float(a[2]),'halfWidthsM':a[3:5].tolist(),'bottomHeightM':float(a[5]),'topHeightM':float(a[6]),'medianReprojectionPx':float(np.median(err)),'p90ReprojectionPx':float(np.percentile(err,90)),'medianLeaveOneCameraOutPx':float(np.median(loo)),'p90LeaveOneCameraOutPx':float(np.percentile(loo,90)),'cornerXYZ':{k:xyz(a,k).tolist() for k in keys},'perTrackMedianPx':{k:float(np.median(err[[r[0]==k for r in rows]])) for k in keys}},'limits':'Manual training-image landmark picks mixed in accuracy; structural square/rectangular assumption, measured corners and model fit, not dense geometry. Verify projected overlays, then actual heldout renders before selecting.'}
(p/'customs-south-clock-592/tower-shell-fit-611-private.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['fit'],indent=2));print([(k,x['xyz'],round(x['medianErrorPx'],2)) for k,x in obs.items()])
