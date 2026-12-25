"""Manual training correspondence on three identifiable static vertical
trunks in the actual lower path. This primarily distinguishes the inner
tree strip from the farther mapped carriageway; no precise tree scan.
Projected overlays allow further independent source confirmation."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');out=p/'street-tree-rows-754';M={int(q['key'][5:]):q for q in json.load(open(p/'central-road-718/manifest.json'))['sources']}
tracks=[[(15,581,763),(40,805,793),(60,1075,799)],[(15,646,769),(40,930,807),(60,1190,809)],[(15,730,780),(40,1002,809),(60,1356,811)],[(15,806,784),(40,1195,822)],[(15,925,801),(40,1382,835)],[(40,674,778),(60,865,798)]]
def proj(P,q):
 C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);Y=(P-C)@R.T;f=q['intrinsicsNormalized'][0];return (.5+f*Y[...,0:2]/Y[...,2:3])*1440,Y[...,2]
rows=[]
for i,tr in enumerate(tracks):
 A=[];b=[]
 for sta,x,y in tr:
  q=M[sta];C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);f=q['intrinsicsNormalized'][0];r=np.array([(x/1440-.5)/f,(y/1440-.5)/f,1.])@R;r/=np.linalg.norm(r);Q=np.eye(3)-np.outer(r,r);A.append(Q);b.append(Q@C)
 P=np.linalg.lstsq(np.concatenate(A),np.concatenate(b),rcond=None)[0];err=[float(np.linalg.norm(proj(P,M[sta])[0]-[x,y])) for sta,x,y in tr];rows.append({'index':i,'baseWorldM':P.tolist(),'trainingObservations':tr,'errorsPx':err,'maxErrorPx':max(err),'acceptedForFurtherValidation':max(err)<3.})
(out/'triangulated-trunk-757-private.json').write_text(json.dumps(rows,indent=2))
for sta,q in M.items():
 if sta not in [15,40,60,80,100]:continue
 im=Image.open(p/'central-road-718'/(q['key']+'.jpg')).convert('RGB');d=ImageDraw.Draw(im)
 for r in rows:
  if not r['acceptedForFurtherValidation']:continue
  P=np.array(r['baseWorldM']);uv,vis=proj(np.array([P,P+[0,5.,0]]),q)
  if vis.min()<=0:continue
  a,b=uv
  if 0<a[0]<1440 and 0<a[1]<1440:
   d.line([tuple(a),tuple(b)],fill='cyan',width=3);d.ellipse((a[0]-7,a[1]-7,a[0]+7,a[1]+7),outline='yellow',width=3);d.text(tuple(a+[9,-13]),str(r['index']),fill='white',stroke_width=1,stroke_fill='black')
 im.crop((0,400,1440,920)).save(out/f'view-{sta}-trunk-757-private.jpg',quality=92)
rep={'proposedTracks':len(rows),'twoViewLowResidualCandidates':sum(r['acceptedForFurtherValidation'] for r in rows),'medianAcceptedMaxPixelResidual':float(np.median([r['maxErrorPx'] for r in rows if r['acceptedForFurtherValidation']])),'limits':'Two training source views triangulate each accepted base; 5 m overlay is provisional height, not a survey. Need confirm projection on separately excluded source before geometry placement.'};(out/'trunk-757-public.json').write_text(json.dumps(rep,indent=2));print(rep)
