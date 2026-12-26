"""Register new provider camera pose metadata to existing Bund frame,
using shared old TRAIN camera positions only. Reserve two old TRAIN
poses for calibration verification; old whole-photo holdout untouched.
Altitude is absent, so west y is a camera-height/plane prior, not
measured depth; Pearl elevated path y remains unassigned. Actual
feature geometry refinement still required.
"""
import json,numpy as np,math
from pathlib import Path
from scipy.spatial.transform import Rotation
p=Path('quality-pilot-387/journey-expansion-1493');d=p/'camera-registration-1505';d.mkdir(exist_ok=True);G=json.load(open(p/'journey-map-plan-1493-public.json'));o=G['originWGS84'];P=json.load(open('capture/poses.json'))['poses'];old={q['id']:q for q in P};A=json.load(open(p/'omitted-camera-metadata-1502/omitted-metadata-1502-private.json'));shared=sorted([q for q in A if q['id']in old and old[q['id']]['role']=='train'],key=lambda q:old[q['id']]['cameraLocalM'][2]);assert len(shared)==8;reserve={1,6};fit=np.array([i not in reserve for i in range(len(shared))])
def loc(q):
 lon,lat=q['computed_geometry']['coordinates'];return np.array([(lon-o['lon'])*o['metersPerDegLon'],(o['lat']-lat)*o['metersPerDegLat']])
X=np.array([loc(q)for q in shared]);Y=np.array([old[q['id']]['cameraLocalM'] for q in shared])[:,[0,2]]
# Old scene coordinate scale was not the approximate OSM linear factors;
# infer only separate axis affines with exact shared camera points.
coef=np.array([np.polyfit(X[fit,i],Y[fit,i],1)for i in range(2)])
def transform(z):return z*coef[:,0]+coef[:,1]
err=np.linalg.norm(transform(X)-Y,axis=1);basis=np.array([[-1,0,0],[0,0,-1],[0,-1,0.]])
Rsrc=np.stack([Rotation.from_rotvec(q['computed_rotation']).as_matrix()@basis for q in shared]);Rold=np.stack([old[q['id']]['rotationCameraToWorld']for q in shared]);# fixed right correction in camera coordinates 
cor=Rotation.from_matrix(np.transpose(Rsrc,(0,2,1))@Rold);C=cor[fit].mean().as_matrix()
pred=Rsrc@C;ang=(Rotation.from_matrix(pred).inv()*Rotation.from_matrix(Rold)).magnitude()*180/math.pi
plane=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def gy(x,z):
 a,b,c=plane['planeYXZ'];y=a*x+b*z+c
 for q in plane['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return float(y)
heights=np.array([old[q['id']]['cameraLocalM'][1]-gy(*Y[i])for i,q in enumerate(shared)]);height=float(np.median(heights[fit]))
# All new provider metadata, not held-out source photos. Old holdout
# identity explicitly excluded from calibration and new acquisition.
P1=json.load(open(p/'original-panoramas-1497/manifest-original-1497-private.json'));new=[x['metadata']|{'role':x['role'],'sequence':x['sequence']}for x in P1]
E=json.load(open(p/'original-panoramas-1504/predeclared-roles-1504-private.json'));roles={x['id']:x['role']for x in E};new += [q|{'sequence':q['_sequence'],'role':roles[q['id']]}for q in A if q['id']in roles]
rows=[];assert len(new)==267 and not set(q['id']for q in new)&set(old)
for q in new:
 x,z=transform(loc(q));R=Rotation.from_rotvec(q['computed_rotation']).as_matrix()@basis@C
 west=q['sequence']!='r2KyS04ZVvRltxAJsOonIe';yp=gy(x,z)+height if west else None
 rows.append({'id':q['id'],'sequence':q['sequence'],'role':q['role'],'candidateCameraLocalM':[float(x),yp,float(z)],'rotationCameraToWorld':R.tolist(),'positionStatus':'provider horizontal registered/height extrapolation prior'if west else 'provider horizontal registered, altitude unresolved','capturedAt':q.get('captured_at')})
check=[{'id':q['id'],'role':'geometry-calibration-reserve'if i in reserve else 'fit','horizontalPositionErrorM':float(err[i]),'rotationAngularErrorDeg':float(ang[i]),'cameraHeightAboveExistingGroundM':float(heights[i])}for i,q in enumerate(shared)]
# Check mapped continuity between old endpoint and new west poses;
# exposure reserves may be excluded from color training.
oldXZ=np.array([q['cameraLocalM']for q in P])[:,[0,2]];west=np.array([np.array(q['candidateCameraLocalM'])[[0,2]].astype('f8')for q in rows if q['sequence']!='r2KyS04ZVvRltxAJsOonIe']);from scipy.spatial import cKDTree
gap=float(cKDTree(oldXZ).query(west)[0].min())
rep={'sharedFitCount':int(fit.sum()),'calibrationReserveCount':int((~fit).sum()),'oldAppearanceHoldoutExcluded':True,'axisAffineCoefficients':coef.tolist(),'providerRotationBasis':basis.tolist(),'rightRotationCorrection':C.tolist(),'fitMedianHorizontalErrorM':float(np.median(err[fit])),'reserveMedianHorizontalErrorM':float(np.median(err[~fit])),'reserveMaxHorizontalErrorM':float(np.max(err[~fit])),'fitMedianAngularErrorDeg':float(np.median(ang[fit])),'reserveMedianAngularErrorDeg':float(np.median(ang[~fit])),'reserveMaxAngularErrorDeg':float(np.max(ang[~fit])),'oldTrainCaptureHeightPriorM':height,'reservedChecks':check,'newCameraMetadataCount':len(rows),'westCameraCount':len(west),'pearlCameraCount':len(rows)-len(west),'oldToNewWestMinHorizontalM':gap,'limits':'Horizontal/rotation transformation from shared old camera metadata only, not independent novel-view geometry. Altitude absent; west extrapolated ground plane/capture height only, Pearl altitude unresolved. Actual depth, stairs, connection and camera calibration must be validated from static image features.'}
(d/'journey-registered-poses-1505-private.json').write_text(json.dumps(rows,indent=2));(d/'registration-1505-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
