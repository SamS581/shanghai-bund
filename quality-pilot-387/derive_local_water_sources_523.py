"""Extract observed water radiance from the same frozen local TRAIN brackets.
Water class approximation is conservative (road-like water labels below the
observed horizon); moving boats and near fixture masks excluded. No generated
pixels. View-dependent appearance only, never interpreted as ground texture."""
import json,cv2,numpy as np
from PIL import Image
from pathlib import Path
import importlib.util
cv2.setNumThreads(2)
p=Path('quality-pilot-387');r=p/'skyline-local-519';q=json.load(open(r/'manifest-private.json'));spec=importlib.util.spec_from_file_location('p',p/'prepare_skyline_sweep_502.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);rows=[]
for k in q['sources']:
 pose=next(x for x in m.poses if x['id']==k);A,L=m.prepare(pose,2048,1024);H,W=L.shape;Y,X=np.mgrid[:H,:W];occ=np.array(Image.open(r/(k+'-occ.png')))>0
 # River just below coast; row cap prevents lower promenade from entering.
 valid=(L==0)&(Y>int(H*.77)+16)&(Y<int(H*.995))&(~occ)
 valid=cv2.erode(valid.astype('u1'),np.ones((7,7),'u1'));# eliminate disconnected small road/person fragments
 n,lab,stats,_=cv2.connectedComponentsWithStats(valid,8);ok=np.zeros(n,bool)
 for j in range(1,n):ok[j]=stats[j,cv2.CC_STAT_AREA]>1000
 valid=ok[lab];alpha=cv2.GaussianBlur(np.uint8(valid)*255,(7,7),1.4);Image.fromarray(np.dstack([A,alpha])).save(r/(k+'-water.png'));rows.append({'source':k,'waterPixels':int(valid.sum())});print(k,int(valid.sum()),flush=True)
(r/'water-source-report.json').write_text(json.dumps({'sources':rows,'limits':'Photo radiance only; water motion and specular highlights vary with viewpoint/time. Retain physical water outside supported source projection.'},indent=2))
