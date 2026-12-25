"""Triangulate actual vendor cart and red umbrella from calibrated public
training crops. Reserve a separate training view for reprojection check.
Manual image correspondences; no people/face geometry."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387/kiosk-training-427');S={r['key']:r for r in json.load(open(p/'manifest.json'))}
ids=['1642779030957543','1720384889483021','1680040887101022','1209757374882596']
marks={
 'blueBackRoofLeft':[[644,345],[405,359],[267,369],[73,385]],
 'blueBackRoofRight':[[680,345],[462,358],[341,368],[156,381]],
 'blueFrontRoofLeft':[[637,357],[398,374],[265,383],[51,402]],
 'blueFrontRoofRight':[[686,354],[465,372],[343,380],[155,396]],
 'blueFrontBaseLeft':[[625,427],[401,458],[275,476],[84,499]],
 'blueFrontBaseRight':[[670,420],[463,452],[350,468],[170,487]],
 'blueFrontCounterLeft':[[637,404],[398,429],[271,447],[73,470]],
 'blueFrontCounterRight':[[680,403],[466,425],[348,444],[174,452]]
}
def ray(i,uv):
 q=S[i];C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);f=q['focal'];x,y=(np.array(uv)-np.array(q['principal']))/f;d=np.array([x,y,1.])@R;return C,d/np.linalg.norm(d)
def fit(ids,pts):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,uv in zip(ids,pts):
  C,d=ray(i,uv);M=np.eye(3)-np.outer(d,d);A+=M;b+=M@C
 return np.linalg.solve(A,b)
def reproj(i,P):
 q=S[i];C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);k=(P-C)@R.T;return k[:2]/k[2]*q['focal']+np.array(q['principal'])
rows={}
for label,pts in marks.items():
 P=fit(ids[:3],pts[:3]);e=[float(np.linalg.norm(reproj(k,P)-uv)) for k,uv in zip(ids,pts)];rows[label]={'worldM':P.tolist(),'fitPixelErrors':e[:3],'reservedPixelError':e[3]};print(label,P.tolist(),e,flush=True)
ui=['1181392581060121','1642779030957543','1720384889483021','1680040887101022'];uv=[[680,320],[536,329],[222,343],[25,353]]
P=fit(ui[:3],uv[:3]);err=[float(np.linalg.norm(reproj(i,P)-pt)) for i,pt in zip(ui,uv)];rows['redUmbrellaApex']={'worldM':P.tolist(),'fitPixelErrors':err[:3],'reservedPixelError':err[3]};print('umbrella',P.tolist(),err,flush=True)
(p/'landmarks-report.json').write_text(json.dumps({'landmarks':rows,'limits':'Public Mapillary training views. Approximate manual image locations, reserved view independent of fit. Vendor structures observed only in dusk capture; not permanent survey.'},indent=2))
