"""Regenerate evaluation crops from the private prepared checkpoint and frozen
training seeds without loading heldout colors into the optimizer."""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from prepare_mapillary_gaussian_pilot import crop,coverage
p=argparse.ArgumentParser()
for name in ['prepared','training_split','resume','additional','out']:p.add_argument(name,type=Path)
a=p.parse_args();cv2.setNumThreads(2)
poses={q['id']:q for q in json.load(open(a.prepared/'poses.json'))['poses']};m=json.load(open(a.training_split));train={q['photoId'] for q in m['train']};held={q['photoId'] for q in m['heldoutCameras']};assert not train&held and all(poses[i]['role']=='holdout' for i in held)
P=np.concatenate([np.load(a.resume)['xyz'],np.load(a.additional)['xyz']]);a.out.mkdir(exist_ok=True,parents=True);rows=[]
for q in m['heldoutCameras']:
 im,mask,world,C,M,f,d,sky=crop(poses[q['photoId']],a.prepared,q['size'],q['directionWorld']);fit=(mask>0)&(coverage(P,C,M,f,q['size'])>0)
 assert np.max(abs(C-np.array(q['C'])))<1e-5 and np.max(abs(M-np.array(q['rotationWorldToCamera'])))<1e-5
 for name,x in [('color',im),('static',mask*255),('fit',fit.astype(np.uint8)*255),('sky',sky*255)]:Image.fromarray(x).save(a.out/(q['id']+'-'+name+'.png'))
 rows.append({**q,'staticPixels':int(mask.sum()),'seedSupportedPixels':int(fit.sum())})
(a.out/'manifest.json').write_text(json.dumps({'source':m['source'],'views':rows},indent=2)+'\n');print('Restored',len(rows),'heldout crops from',len(held),'complete photographs',flush=True)
