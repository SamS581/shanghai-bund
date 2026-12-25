"""Measure the vertical lower clock tower shaft directly, replacing the
visibly incorrect sloping interpolated geometry with rectangular masonry.
Manual upper and lower side-edge observations from calibrated training
panoramas. Jointly fit center/width/height, preserve measured clock azimuth.
Occluded base corners left out. Validate against independent actual views."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
p=Path('quality-pilot-387');src=(p/'fit_customs_tower_shell_611.py').read_text();exec(compile(src[:src.index('obs={}')],'shared_rays','exec'))
core=json.load(open(p/'customs-south-clock-592/tower-shell-fit-611-private.json'))['fit'];cx,cz=core['centerXZ'];ang=np.deg2rad(core['orientationEastDeg']);E=np.array([np.cos(ang),0,np.sin(ang)]);N=np.array([np.sin(ang),0,-np.cos(ang)])
tracks={
 'SE-top':('n',{-20:(575,626.5),0:(571.5,628.5),30:(559.5,632),55:(556,633),75:(555,634)}),
 'SE-bottom':('n',{-20:(575,660),0:(571.5,664),30:(559.5,682.5),55:(556,685),75:(555,691.5)}),
 'NW-top':('n',{-20:(649,625),0:(653,629),30:(659,637.5),55:(666.5,641.5),75:(667,655)}),
 'NW-bottom':('n',{55:(666.5,685.5),75:(667,684)}),
 'NE-top':('s',{155:(653,632),175:(645,633),205:(635.5,627.5),235:(625.5,625),265:(621,617.5),285:(618,614)}),
 'NE-bottom':('s',{155:(653,683.5),175:(645,676),205:(635.5,666.5),235:(625.5,652.5),265:(621,645),285:(618,645)}),
 'SW-top':('s',{155:(552.5,642),175:(549.5,639),205:(555.5,630)})
}
sign={'SE':(1,-1),'NE':(1,1),'NW':(-1,1),'SW':(-1,-1)};rows=[]
for k,(side,rr) in tracks.items():
 for z,u in rr.items():rows.append((k,side,z,D[side,z],np.array(u)))
def xyz(a,k):
 x,z,he,hn,bot,top=a;e,n=sign[k[:2]];return np.array([x,top if k.endswith('top') else bot,z])+E*he*e+N*hn*n
def residual(a,rows):return np.concatenate([px(xyz(a,k),q)-u for k,sd,z,q,u in rows])
a0=[cx,cz,5.1,5.1,39,49]
bounds=([cx-2,cz-2,3.75,3.75,33,46],[cx+2,cz+2,6.75,6.75,45,52])
fit=least_squares(lambda a:residual(a,rows),a0,bounds=bounds,loss='soft_l1',f_scale=3,max_nfev=400);a=fit.x
err=np.linalg.norm(residual(a,rows).reshape(-1,2),axis=1);loo=[]
for sd,z in sorted(set((sd,z) for _,sd,z,_,_ in rows)):
 tr=[r for r in rows if (r[1],r[2])!=(sd,z)];te=[r for r in rows if (r[1],r[2])==(sd,z)];b=least_squares(lambda x:residual(x,tr),a,bounds=bounds,loss='soft_l1',f_scale=3,max_nfev=200).x;loo.extend(np.linalg.norm(residual(b,te).reshape(-1,2),axis=1).tolist())
report={'centerXZ':a[:2].tolist(),'orientationEastDeg':core['orientationEastDeg'],'halfWidthsM':a[2:4].tolist(),'bottomHeightM':float(a[4]),'topHeightM':float(a[5]),'medianReprojectionPx':float(np.median(err)),'p90ReprojectionPx':float(np.percentile(err,90)),'medianLeaveOneCameraOutPx':float(np.median(loo)),'p90LeaveOneCameraOutPx':float(np.percentile(loo,90)),'perTrackMedianPx':{k:float(np.median(err[[r[0]==k for r in rows]])) for k in tracks},'cornerXYZ':{k:xyz(a,k).tolist() for k in tracks},'tracks':tracks,'limits':'Lower shaft inferred upright rectangular model, approximate manual tracks; bottom corners may be partly occluded. Fit quality measured, not dense scan. Need render and silhouette validation.'}
(p/'customs-south-clock-592/lower-shaft-fit-612-private.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='tracks'},indent=2))
