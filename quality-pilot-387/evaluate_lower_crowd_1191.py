"""Independent whole-photo qualitative comparison plus exact rendered
crowd-ID projected coverage in predeclared lower plaza ROIs. The earlier
low-resolution semantic reference masks miss distant pedestrians, so report
them only as conservative detections; they are not ground truth."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'lower-street-crowd-1191-actual';b=p/'wide-edge-crowd-1182-actual';q=p/'lower-street-crowd-1189';src=p/'route-crowd-990';rows=[];proof=Image.new('RGB',(1920,2*345),'#222');dr=ImageDraw.Draw(proof)
for j,k in enumerate(['north-reserve','south-reserve']):
 if not (d/(k+'-lower-oidn.png')).exists():continue
 M=np.asarray(Image.open(q/(k+'-lower-roi-private.png')))>0;S=np.asarray(Image.open(src/(k+'-people-993-private.png')))>0
 row={'view':k,'fixedLowerROIpx':int(M.sum()),'sourceConservativeSemanticCoverage':float(S[M].mean())}
 for i,(path,label) in enumerate(((src/(k+'-native-993-private.png'),'Independent reference'),(b/(k+'-wide-oidn.png'),'Upper promenade crowd candidate'),(d/(k+'-lower-oidn.png'),'Also add lower plaza crowd candidate'))):
  im=Image.open(path).convert('RGB');proof.paste(im,(640*i,345*j+22));dr.text((640*i+4,345*j+4),label,fill='white')
  if i:
   exr=next(path.parent/(path.name.replace('-oidn.png','')) for _ in [0])/'crowd-id-0001.exr';A=cv2.imread(str(exr),cv2.IMREAD_UNCHANGED);assert A is not None and A.shape[:2]==M.shape
   if A.ndim==3:A=A[:,:,0]
   person=abs(A-32760.)<.1
   row['upperCandidateCoverage' if i==1 else 'lowerCandidateCoverage']=float(person[M].mean())
 rows.append(row)
proof.save(d/'comparison-1191-private.jpg',quality=94);(d/'evaluation-1191-public.json').write_text(json.dumps({'rows':rows,'limits':'Independent original source color visual comparison; actual render crowd-ID coverage. Source semantic class misses small distant people, no claimed accuracy increase against it. No tracked people, only generic licensed synthetic placements.'},indent=2));print(rows)
