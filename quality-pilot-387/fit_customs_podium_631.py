"""Fit the two actual east-facing stone pedestal piers on Customs House
from north/south native training crops. Fit physical rectangular cap extents
in each camera (manual top silhouettes), shared vertical plinth baseline.
Use robust loss and held-one-camera-out diagnostics, not holdout photos."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
P=Path('quality-pilot-387');N=P/'customs-north-clock-598';S=P/'customs-south-clock-592'
D={('n',int(q['key'].replace('view-',''))):q for q in json.load(open(N/'manifest.json'))['sources']};D.update({('s',int(q['key'].replace('view-',''))):q for q in json.load(open(S/'manifest.json'))['sources']})
f=json.load(open(S/'lower-shaft-fit-612-private.json'));theta=np.deg2rad(f['orientationEastDeg']);E=np.array([np.cos(theta),0,np.sin(theta)]);Nw=np.array([np.sin(theta),0,-np.cos(theta)]);C=np.array([f['centerXZ'][0],0,f['centerXZ'][1]])
# Observed bounding horizontal extent and y center of visible cap top (x0,x1,y);
# occasional y coordinate of lower pier center at horizontal podium plinth.
# North-camera image left = southern end; south-camera image right = northern end.
O={
 'south':{('n',-20):(554.5,571.5,657.5,None),('n',0):(548,565,664,None),('n',30):(534,557,671,None),('n',55):(523.5,552,676,726),('n',75):(520.5,550.5,675.5,730),('n',90):(526,552,668,None),('n',100):(533,556,665,724)},
 'north':{('n',75):(646,667,654,None),('n',90):(651,676,656,718.6),('n',100):(661,685,660,722.6),('s',135):(666,695,675,None),('s',155):(660,682,674,723.4),('s',175):(648.5,672.5,673.5,711.5),('s',205):(639,657,659,696.2),('s',235):(628,644,654,683.5),('s',265):(628,640,640,663.5)}
}
def project(X,q):
 C0=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);w,h=q['imageSize'];fx,fy,cx,cy=q['intrinsicsNormalized'];v=(np.array(X)-C0)@R.T;return v[...,:2]/v[...,2,None]*[w*fx,h*fy]+[w*cx,h*cy]
# Shared east line, pier positions separated along longitudinal axis. 
# x denotes distance along east normal; n denotes along north tangent.
def points(a,which):
 e,ns,nn,top,bot,hW,hD=a;n=ns if which=='south' else nn;center=C+e*E+n*Nw
 corners=np.array([center+i*hD*E+j*hW*Nw+[0,top,0] for i in [-1,1] for j in [-1,1]])
 return center,corners
rows=[(k,sd,z,obs) for k,tr in O.items() for (sd,z),obs in tr.items()]
def residual(a,rows):
 r=[]
 for k,sd,z,(x0,x1,y,base) in rows:
  q=D[sd,z];center,corners=points(a,k);uv=project(corners,q);r.extend([uv[:,0].min()-x0,uv[:,0].max()-x1,(uv[:,1].min()+uv[:,1].max())*.5-y])
  if base is not None:r.append(project(center+[0,a[4],0],q)[1]-base)
 return np.array(r)
a0=[5.6,-6.5,6.5,42.5,36.5,1.35,1.25]
bounds=([1.5,-12,2,39,32,.65,.6],[10,-2,12,47,40,3.0,3.0])
fit=least_squares(lambda a:residual(a,rows),a0,bounds=bounds,loss='soft_l1',f_scale=2.5,max_nfev=300);a=fit.x;e=np.abs(residual(a,rows));loo=[]
for sd,z in sorted({(q[1],q[2]) for q in rows}):
 tr=[r for r in rows if (r[1],r[2])!=(sd,z)];te=[r for r in rows if (r[1],r[2])==(sd,z)]
 b=least_squares(lambda a:residual(a,tr),a,bounds=bounds,loss='soft_l1',f_scale=2.5,max_nfev=250).x;loo.extend(np.abs(residual(b,te)))
rep={'axisCenterXZ':f['centerXZ'],'orientationEastDeg':f['orientationEastDeg'],'eastOffsetM':float(a[0]),'southAlongNorthM':float(a[1]),'northAlongNorthM':float(a[2]),'capTopHeightM':float(a[3]),'plinthBaseHeightM':float(a[4]),'capHalfWidthM':float(a[5]),'capHalfDepthM':float(a[6]),'southCenterXZ':points(a,'south')[0][[0,2]].tolist(),'northCenterXZ':points(a,'north')[0][[0,2]].tolist(),'medianFitPx':float(np.median(e)),'p90FitPx':float(np.percentile(e,90)),'medianLeaveOneCameraOutPx':float(np.median(loo)),'p90LeaveOneCameraOutPx':float(np.percentile(loo,90)),'observations':{k:{f'{sd}-{z}':obs for (sd,z),obs in tr.items()} for k,tr in O.items()},'limits':'Manual cap silhouette bounding extent and lower edge height; square/rectangular shared pier/cap approximation, vertical alignment and base partially occluded. Diagnose actual overlay and independent renderer; not a dense scan.'}
(S/'podium-fit-631-private.json').write_text(json.dumps(rep,indent=2));print(json.dumps({k:v for k,v in rep.items() if k!='observations'},indent=2))
