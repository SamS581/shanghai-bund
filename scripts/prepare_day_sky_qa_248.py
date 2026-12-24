import json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from PIL import Image
root=Path('daytime-prepared/day');m=json.load(open(root/'manifest.json'));G=json.load(open('bund-progress/data/reconstruction/photoreal-daylight-and-rigid-georef.json'))['rigidAlignment']['results']['day'];W=np.array(G['worldFromRelativeModel']);pivot=np.array(G['pivotWorldM']);out=Path('day-sky-qa-248');out.mkdir(exist_ok=True)
rows=[]
for q in [v for v in m['views'] if v['role']=='holdout']:
 R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix()@W.T;C=pivot+W@(np.asarray(q['cameraWorldM'])-pivot);quat=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
 im=Image.open(root/'holdout/images'/q['name']).convert('RGB').crop((192,0,1344,1152)).resize((512,512),Image.Resampling.LANCZOS);a=np.array(im,np.float32)/255;mask=(np.indices((512,512))[0]<128)&(a.mean(-1)>.62)&((a.max(-1)-a.min(-1))<.13)&(a[...,2]>a[...,0]-.035)
 im.save(out/(q['photoId']+'-ref.jpg'),quality=95);Image.fromarray(np.uint8(mask)*255).save(out/(q['photoId']+'-mask.png'));rows.append({'id':q['photoId'],'view':{'quatWXYZ':quat.tolist(),'cameraWorldM':C.tolist(),'name':q['name']},'fov':float(np.rad2deg(2*np.arctan(576/610.9115699039)))})
json.dump(rows,open('day-sky-248-cases.json','w'),indent=2)
