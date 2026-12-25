"""Private authorized owner DAY training imagery recovered from the prior
wide-day 306 train-only archive. Keep only observed skyline alpha mask and
source image pixels; no private original photos, EXIF, pose table or image
IDs in the public repository. Preserve earlier source camera convention."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
p=Path('quality-pilot-387/private-day-sources-454');p.mkdir(exist_ok=True)
d=Path('private-day-wide-306');m=json.load(open(d/'manifest.json'));O=np.asarray(m['worldOriginM'])
views=[q for q in m['views'] if q['role']=='train' and q['provenance']=='owner'];assert len(views)==11
rows=[];residuals=[]
for i,q in enumerate(views):
 name=q['name'];im=Image.open(d/'train/images'/name).convert('RGB')
 maskfile=d/'train/masks'/(Path(name).stem+'.png')
 if not maskfile.exists():maskfile=d/'train/masks'/(name+'.png')
 mask=Image.open(maskfile).convert('L');assert im.size==mask.size and tuple(im.size)==tuple(q['size'])
 w,h=im.size;C=np.asarray(q['cameraWorldM']);qw,qx,qy,qz=q['quatWXYZ'];R=Rotation.from_quat([qx,qy,qz,qw]).as_matrix()
 res=float(np.linalg.norm(R@(C-O)+q['translation']));assert res<1e-3;residuals.append(res)
 K=np.asarray(q['K']);assert K.shape==(3,3);K=[float(K[0,0]/w),float(K[1,1]/h),float(K[0,2]/w),float(K[1,2]/h)]
 rgb=np.asarray(im).copy();alpha=np.asarray(mask);rgb[alpha==0]=0;key=f'owner-day-{i:02d}';f=p/(key+'.png');Image.fromarray(np.dstack([rgb,alpha])).save(f,compress_level=4)
 rows.append({'key':key,'mode':'day','sourceFile':str(f),'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'intrinsicsNormalized':K,'imageSize':[w,h],'source':'Private owner-authorized training photograph, skyline pixels only','actualBuildingPixels':int((alpha>127).sum()),'limits':'Previously calibrated owner TRAIN source, mask and world coordinates recovered privately.'})
(p/'manifest.json').write_text(json.dumps({'sources':rows,'limits':'Private source data and calibrated poses; never commit or publish this manifest.'},indent=2))
rep={'ownerTrainingViews':len(rows),'eligibleMaskedPixels':sum(q['actualBuildingPixels'] for q in rows),'medianCoordinateConsistencyM':float(np.median(residuals)),'maximumCoordinateConsistencyM':float(np.max(residuals)),'limits':'Recovered earlier train-only wide day calibration; coordinate convention check, not new independent pose validation.'};(p/'aggregate-report.json').write_text(json.dumps(rep,indent=2));print(rep)
