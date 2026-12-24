"""Prepare calibrated square centre crops for actual browser evaluation.
The private input manifest and images are never included in the repository."""
import argparse,json,math,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
m=json.load(open(a.dataset/'manifest.json'));O=np.array(m['worldOriginM']);rows=[]
for j,q in enumerate(v for v in m['views'] if v['role']=='holdout'):
 w,h=q['size'];K=np.array(q['K']);assert abs(K[0,0]-K[1,1])<.01
 assert abs(K[0,2]-(w-1)/2)<1 and abs(K[1,2]-(h-1)/2)<1
 R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix()
 C=O-R.T@np.array(q['translation'])
 i=q['photoId'] if q['provenance']=='public' else 'owner-private-holdout'
 box=((w-h)//2,0,(w+h)//2,h)
 for kind,fn in [('ref',a.dataset/'holdout/images'/q['name']),('mask',a.dataset/'holdout/masks'/(Path(q['name']).stem+'.png'))]:
  im=Image.open(fn).convert('RGB' if kind=='ref' else 'L').crop(box).resize((512,512),Image.Resampling.LANCZOS if kind=='ref' else Image.Resampling.NEAREST)
  im.save(a.out/(i+'-'+kind+('.jpg' if kind=='ref' else '.png')))
 rows.append({'id':i,'provenance':q['provenance'],'view':{'quatWXYZ':q['quatWXYZ'],'cameraWorldM':C.tolist(),'name':i},'fov':math.degrees(2*math.atan(h/(2*K[1,1])))})
json.dump(rows,open(a.out/'day-field-cases.json','w'),indent=2)
print('heldout views',len(rows))
