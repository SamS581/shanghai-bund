"""Geographic yaw/level calibration of officially downloaded 2026 panoramas.
Manually marked three separated Pudong tower tips in 1000x500 normalized
preview coordinates. Fit two and evaluate the third; camera height assumed.
The map locations and heights have their own uncertainty.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('frames',type=Path);p.add_argument('report',type=Path);a=p.parse_args()
m=json.loads(Path('data/bund-osm.json').read_text());lat0,lon0=m['origin'];mx=111320*np.cos(np.radians(lat0))
# Exact identifiers and geographic link coordinates from Mapillary image details.
# The site reports original resolution 7680x3840 but public Download image
# served a 2048x1024 equirectangular JPEG. Do not call it full resolution.
inputs=[
 ('29582759011373519',31.238853461549,121.48634117122,'17:08:40',[[242,179],[329,203],[343,185]]),
 ('2094745894559860',31.239242044047,121.48628199247,'17:09:16',[[252,179],[334,203],[349,185]]),
 ('1888609395834269',31.239617731084,121.48620921802,'17:09:48',[[264,179],[342,202],[358,185]]),
 ('1631186428690159',31.239670081895,121.48620954087,'17:09:52',[[265,179],[343,203],[358,186]]),
 ('1619003929977744',31.239723469812,121.48621436762,'17:09:56',[[266,179],[343,203],[359,185]])]
names=['Oriental Pearl','World Financial Center','Shanghai Tower']
xyz=[]
for id in ['40778038','10691100','165792123']:
 b=next(b for b in m['east'] if b['id']==id);x,z=(817.2718,-218.8545) if id=='40778038' else np.array(b['ring']).mean(axis=0);xyz.append([x,b['height'],z])
xyz=np.array(xyz)
def ray(p):
 u,v=np.array(p).T;az=2*np.pi*u/1000;el=(.5-v/500)*np.pi
 # camera frame right=east when u=.25; y vertical and z south.
 return np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],axis=-1)
def norm(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
def angle(a,b):return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=-1),-1,1)))
out=[]
for id,lat,lon,time,marks in inputs:
 f=a.frames/f'{id}.jpg';C=np.array([(lon-lon0)*mx,6.0,(lat0-lat)*111125])
 A=ray(marks);B=norm(xyz-C)
 errs=[]
 for i in range(3):
  train=[j for j in range(3) if j!=i];R,_=Rotation.align_vectors(B[train],A[train]);errs.append(float(angle(R.apply(A[i]),B[i])))
 R,_=Rotation.align_vectors(B,A)
 out.append({'id':id,'captureKey':'WS85oqDfABQcTmxRhGF0uv','username':'andreymaznyak','sourceLink':f'https://www.mapillary.com/app/?pKey={id}','latitude':lat,'longitude':lon,'captureTimeLocal':f'2026-11-20T{time}+08:00','sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'exportSize':[2048,1024],'originalReportedSize':[7680,3840],'cameraLocalM':C.tolist(),'assumedCameraY_M':6.0,'observedTowerTips1000x500':dict(zip(names,marks)),'rotationCameraToWorld':R.as_matrix().tolist(),'fitAngularErrorDeg':angle(R.apply(A),B).tolist(),'leaveOneOutErrorDeg':errs})
 print(id,'C=',np.round(C,2),'fit',np.round(angle(R.apply(A),B),2),'holdout',np.round(errs,2))
report={'license':'CC BY-SA 4.0','credit':'andreymaznyak / Mapillary','licenseLink':'https://creativecommons.org/licenses/by-sa/4.0/','sourceUse':'Official Mapillary web image download; no private API, full-resolution access has not been obtained.','calibrationLimits':'Manual approximate tower-tip marks on 1000x500 normalized images, GPS positions from public image details, nominal map heights and assumed camera datum. No survey precision or per-pixel geometry implied.','captures':out}
a.report.write_text(json.dumps(report,indent=2)+'\n')
