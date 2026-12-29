"""Locked source-cell leaf origins projected directly onto whole training and
reserved panoramas, including oblique source views. Not a rendered visibility
test or individual leaf survey; no fitting or adjustment from reserves."""
import json,io,zipfile,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import maximum_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-middle-source-leaf-facets-private.npz');P=D['vertices'].reshape(-1,5,3).mean(1);Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');A=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);res=[]
for row,q in enumerate(A):
 O=np.asarray(q['cameraLocalM'])@B.T;d=P-O;dist=np.linalg.norm(d,axis=1);ok=(dist>2.5)&(dist<34)
 if ok.sum()<1000:continue
 r=(d[ok]@B)@np.asarray(q['rotationCameraToWorld']);r/=np.linalg.norm(r,axis=1,keepdims=True);theta=np.arctan2(-r[:,0],r[:,2]);el=np.arcsin(np.clip(r[:,1],-1,1));u=(theta/(2*np.pi)+.5)%1;t=.5-el/np.pi;L=np.array(Image.open(io.BytesIO(Z.read(q['role']+'/'+q['id']+'-labels.png'))));h,w=L.shape;uv=np.stack([(u*w).astype(int)%w,np.clip((t*h).astype(int),0,h-1)],1);mask=np.zeros((h,w),bool);mask[uv[:,1],uv[:,0]]=True;mask=maximum_filter(mask,size=3);valid=np.isin(L,[2,8,10]);veg=L==8;total=(mask&valid).sum()
 if total<300:continue
 res.append(dict(row=row,role=q['role'],staticProjectionPixels=int(total),vegetationFraction=float((mask&veg).sum()/total)))
print('reserved',[(q['row'],q['staticProjectionPixels'],round(q['vegetationFraction'],3))for q in res if q['role']=='holdout'])
for role in ('train','holdout'):
 a=[q['vegetationFraction']for q in res if q['role']==role];print(role,len(a),float(np.median(a))if a else None)
(R/'original-corridor-middle-source-leaf-whole-panorama-projection-private.json').write_text(json.dumps(dict(views=res,limits='Projected leaf origin neighborhoods in whole source semantic masks; visibility/alpha not modeled; no reserved fit.'),indent=2))
