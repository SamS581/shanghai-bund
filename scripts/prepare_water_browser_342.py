"""Freeze a three-position independent water-only browser test.
No rail candidate or facade candidate included, only changed dusk water."""
from pathlib import Path
import json,shutil,os
import cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import compare_dusk_water_direction_341 as w
base=Path('release335');out=Path('water-browser-342');qa=Path('water-browser-qa-342');qa.mkdir(exist_ok=True);rows=[];w.S=256
for k in [2,13,25]:
 q=w.held[k];ref,mask,_=w.run(q,[]);name=f'water-{k}';fw=np.array([1.,-.13,0.]);fw/=np.linalg.norm(fw);R=np.stack([[0,0,1],-np.cross([0,0,1],fw),fw]);quat=Rotation.from_matrix(R).as_quat();row={'label':name,'mode':'dusk','fov':75,'view':{'name':name,'cameraWorldM':q['cameraLocalM'],'quatWXYZ':quat[[3,0,1,2]].tolist()}};rows.append(row)
 (qa/(name+'.json')).write_text(json.dumps([row]));Image.fromarray(np.uint8(np.clip(ref,0,1)*255+.5)).save(qa/(name+'-ref.png'));Image.fromarray(np.uint8(mask)*255).save(qa/(name+'-mask.png'));print(name,int(mask.sum()))
(qa/'cases.json').write_text(json.dumps(rows,indent=2))
for v in ('baseline','candidate'):
 fs=out/v/'Full-scene';fs.mkdir(parents=True,exist_ok=True)
 for p in (base/'Full-scene').iterdir():
  if p.is_file() and not (fs/p.name).exists():os.link(p,fs/p.name)
 shutil.copyfile('bund-progress/dist-quality/Bund-quality-viewer.html',out/v/'Bund-quality-viewer.html')
 if v=='candidate':
  m=json.load(open(fs/'scene-manifest.json'));m['version']='0.342-candidate';m['environment']['duskDirectionalReflectionMix']=1
  (fs/'scene-manifest.json').unlink();(fs/'scene-manifest.json').write_text(json.dumps(m,separators=(',',':')))
 print(v,len(list(fs.iterdir())))
