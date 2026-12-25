"""Metric multiview fit of the Customs House front clock center/cap and HSBC
dome central cap from calibrated native training photos. Hand-marked visible
features, no reserved whole-photo pixels in fit."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387');sources=json.load(open(p/'west-landmarks-483/manifest.json'))['sources'];D={q['key']:q for q in sources}
# Native 1024 x1024 coordinates marked from magnified same-crop images.
tracks={
 'customsFrontClockCenter':('customs',[(500.5,484),(533,475.5),(571.5,484),(574,504),(566,510.5)]),
 'customsFlagpoleBase':('customs',[(513.5,408),(534.5,398),(557.5,410),(555.5,434),(550,448)]),
 # Lantern roof edge center above the hemispherical stone dome, same
 # architectural landmark visible across each station.
 'hsbcLanternBase':('hsbc',[(519,386),(582,369),(632,380),(635,414),(618.5,441)]),
}
report={}
for key,(typ,xy) in tracks.items():
 C=[];V=[]
 for i,(u,v) in enumerate(xy):
  q=D[f'{typ}-{i}'];w,h=q['imageSize'];fx,fy,cx,cy=np.array(q['intrinsicsNormalized'])*[w,h,w,h];R=np.array(q['rotationWorldToCamera']);r=np.array([(u+.5-cx)/fx,(v+.5-cy)/fy,1.])@R;r/=np.linalg.norm(r);C.append(q['cameraWorldM']);V.append(r)
 C=np.array(C);V=np.array(V)
 def solve(ids):
  M=np.eye(3)-V[ids,:,None]*V[ids,None,:];return np.linalg.solve(M.sum(0),(M@C[ids,:,None]).sum(0).ravel())
 X=solve(np.arange(5));err=[]
 for i,(u,v) in enumerate(xy):
  q=D[f'{typ}-{i}'];r=np.asarray(q['rotationWorldToCamera'])@(X-np.asarray(q['cameraWorldM']));w,h=q['imageSize'];fx,fy,cx,cy=np.asarray(q['intrinsicsNormalized'])*[w,h,w,h];err.append(float(np.linalg.norm([fx*r[0]/r[2]+cx-u-.5,fy*r[1]/r[2]+cy-v-.5])))
 report[key]={'worldM':X.tolist(),'medianReprojectionPx':float(np.median(err)),'errorsPx':err,'leaveOneViewWorldM':[solve(np.array([i for i in range(5) if i!=k])).tolist() for k in range(5)],'nativeTrainingPixels':xy}
(p/'west-landmarks-483-fit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
