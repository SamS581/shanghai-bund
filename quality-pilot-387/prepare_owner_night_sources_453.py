"""Private authorized owner training imagery: actual masked city pixels only.
No owner names, EXIF, raw photography, poses or private derivative assets may
be published. Complete prior holdout photos excluded. Actual camera fits
already validated in the earlier project; use same world coordinate origin."""
import json,numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');d=p/'private-night-sources-453';d.mkdir(exist_ok=True)
m=json.load(open('private-night-train/manifest.json'));O=np.asarray(m['worldOriginM']);rows=[];err=[]
for i,q in enumerate([a for a in m['views'] if a['role']=='train']):
 name=q['name'];im=Image.open(Path('private-night-train/train/images')/name).convert('RGB');mask=Image.open(Path('private-night-train/train/masks')/(name+'.png')).convert('L');assert im.size==mask.size and list(im.size)==q['size'];w,h=im.size;C=np.asarray(q['cameraWorldM']);qw,qx,qy,qz=q['quatWXYZ'];R=Rotation.from_quat([qx,qy,qz,qw]).as_matrix();res=float(np.linalg.norm(R@(C-O)+q['translation']));assert res<1e-3;err.append(res)
 K=np.asarray(q['K']);K=[float(K[0,0]/w),float(K[1,1]/h),float(K[0,2]/w),float(K[1,2]/h)]
 rgb=np.asarray(im).copy();alpha=np.asarray(mask);rgb[alpha==0]=0;key=f'owner-night-{i:02d}';f=d/(key+'.png');Image.fromarray(np.dstack([rgb,alpha])).save(f,compress_level=5)
 rows.append({'key':key,'mode':'night','sourceFile':str(f),'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'intrinsicsNormalized':K,'imageSize':[w,h],'source':'Private owner-authorized masked skyline training photograph','actualBuildingPixels':int((alpha>127).sum()),'limits':'Private actual owner training-only source; no other pixels or EXIF retained.'})
assert len(rows)==m['trainViews'];(d/'manifest.json').write_text(json.dumps({'sources':rows,'limits':'Private derivative and calibrated poses; keep local and in authorized private project storage only.'},indent=2));rep={'ownerTrainingViews':len(rows),'earlierWholePhotoHoldoutsExcluded':m['holdoutViews'],'eligibleMaskedPixels':sum(q['actualBuildingPixels'] for q in rows),'medianCoordinateConsistencyM':float(np.median(err)),'limits':'Previously established calibration, masked city pixels only, no new independent photo-calibration claim.'};(d/'aggregate-report.json').write_text(json.dumps(rep,indent=2));print(rep)
