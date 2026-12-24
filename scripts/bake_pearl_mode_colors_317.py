"""Mode-specific fallback vertex RGB from locally registered actual training
photos. Each variant stays distinct (overcast, clear, cyan and pink night).
Unobserved colors inferred from same component; variant assets private."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
cv2.setNumThreads(1)
out=Path('alternate-pearl-316-private');meta=json.load(open(out/'localized-source-manifest.json'));D=np.load('pearl-313/pearl-model.npz');P=D['vertices'];G=D['component'];V=len(P);O=np.array([58.79286488137843,2.0385003113340723,226.02270036709996]);variants={};AX,AZ=883.4889083593732,-251.6992518569958
for name,rows in meta.items():
 C=[];W=[]
 for q in rows:
  photo=np.asarray(Image.open(out/q['colorFile']).convert('RGBA'),dtype='f4')/255;dep=np.asarray(Image.open(out/q['depthFile']).convert('RGBA'));h,w=dep.shape[:2]
  R=np.array(q['rotationWorldToCamera']);T=np.array(q['translationLocal']);K=np.array(q['intrinsicsNormalized']);pc=(P-O)@R.T+T;z=pc[:,2];u=pc[:,0]/z*K[0]*w+K[2]*w-.5;v=pc[:,1]/z*K[1]*h+K[3]*h-.5
  U=np.clip(np.rint(u).astype(int),0,w-1);Y=np.clip(np.rint(v).astype(int),0,h-1);d=(dep[Y,U,0].astype('f4')*256+dep[Y,U,1])*(1600/65535);valid=(u>=0)&(v>=0)&(u<w)&(v<h)&(dep[Y,U,3]>230)&(np.abs(d-z)<np.maximum(3,z*.009))
  color=np.concatenate([cv2.remap(photo[:,:,:3],u[k:k+16000].reshape(-1,1).astype('f4'),v[k:k+16000].reshape(-1,1).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3) for k in range(0,V,16000)])
  C.append(color);W.append(valid.astype('f4'))
 if not rows:continue
 C=np.stack(C);W=np.stack(W);count=W.sum(0);obs=count>0;avg=(C*W[...,None]).sum(0)/np.maximum(count[:,None],1)
 # Preserve true mode color, including illuminated bands. Unobserved backside
 # inferred using closest reflected same-component colored vertex.
 for g in np.unique(G):
  good=(G==g)&obs;bad=(G==g)&~obs
  if not good.any():
   # If no component evidence (e.g. thin antenna), borrow nearest color
   # from the closest height across all observed geometry.
   good=obs
  if not good.any():avg[bad]=[.12,.12,.12];continue
  pp=P.copy();pp[:,0]=AX-np.abs(pp[:,0]-AX);pp[:,1]*=4;ids=np.flatnonzero(good);idx=cKDTree(pp[ids]).query(pp[bad])[1];avg[bad]=avg[ids[idx]]
 file='pearl-color-'+name+'-317.bin';np.ascontiguousarray(np.clip(avg,0,1),dtype='<f4').tofile(out/file)
 variants[name]={'colorFile':file,'vertices':V,'observedColorVertices':int(obs.sum()),'inferredColorVertices':int((~obs).sum()),'sources':len(rows)}
(out/'mode-colors-report.json').write_text(json.dumps(variants,indent=2));print(variants)
