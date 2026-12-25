"""Reject depth-supported points that project onto a known physical silhouette
in any calibrated source. Require true photographed building masks in at
least three independent source views outside modeled silhouette (+margin).
Remove small isolated components: do not promote floating fragments."""
import numpy as np,json,cv2,shutil
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');base=p/'stereo-gap-mesh-418';out=p/'stereo-gap-mesh-423';out.mkdir(exist_ok=True)
sources=[]
for s in json.load(open(p/'physical-sources-413-east/manifest.json'))['sources']:
 if s['mode']!='dusk':continue
 q=np.load(p/'physical-sources-413-east'/(s['key']+'-visibility.npz'));I=q['objectId'];h,w=I.shape
 # 7 px extra silhouette margin prevents misplaced depth fragments near towers.
 silhouette=cv2.dilate(np.uint8(I>0),np.ones((15,15),'u1'))>0
 a=np.asarray(Image.open(s['sourceFile']).convert('RGBA').resize((w,h),Image.Resampling.BOX))[...,3]>160
 sources.append((s,silhouette,a))
r=json.load(open(base/'report.json'));rows=[]
for sr in r['sources']:
 i=sr['sourceId'];q=np.load(base/(i+'-mesh.npz'));X=q['positions'];F=q['triangles'];C=X[F].mean(1);inside=np.zeros(len(F),'u1');supported=np.zeros(len(F),'u1');visible=np.zeros(len(F),'u1')
 for s,I,A in sources:
  P=C-np.asarray(s['cameraWorldM']);R=np.asarray(s['rotationWorldToCamera']);K=np.asarray(s['intrinsicsNormalized']);cam=P@R.T;uv=(cam[:,:2]/np.maximum(cam[:,2,None],1e-6)*K[:2]+K[2:])*[I.shape[1],I.shape[0]];xy=np.floor(uv).astype('i4');valid=(cam[:,2]>0)&(xy[:,0]>=0)&(xy[:,0]<I.shape[1])&(xy[:,1]>=0)&(xy[:,1]<I.shape[0]);idx=np.where(valid)[0];x=xy[idx,0];y=xy[idx,1];visible[idx]+=1;inside[idx]+=I[y,x];supported[idx]+=A[y,x]&~I[y,x]
 keep=(inside==0)&(supported>=3)&(visible>=3)&(C[:,1]>10)
 f=F[keep]
 if len(f)<25:continue
 # Build connected components among selected mesh vertices, then discard
 # isolated fragments with fewer than 25 triangles or <5m height extent.
 U,inv=np.unique(f,return_inverse=True);J=inv.reshape(-1,3);a=J.ravel();b=J[:,[1,2,0]].ravel();G=coo_matrix((np.ones(len(a)),(a,b)),shape=(len(U),len(U))).tocsr();_,lab=connected_components(G,directed=False);groups=lab[J[:,0]];count=np.bincount(groups,minlength=lab.max()+1);selected=np.zeros(len(f),bool)
 for g in np.unique(groups):
  if count[g]<25:continue
  st=groups==g;points=X[f[st]].reshape(-1,3)
  if np.ptp(points[:,1])<5 or np.ptp(points[:,[0,2]],axis=0).max()<5:continue
  selected[st]=True
 f=f[selected]
 if not len(f):continue
 u,iv=np.unique(f,return_inverse=True);np.savez_compressed(out/(i+'-mesh.npz'),positions=X[u],uv=q['uv'][u],triangles=iv.reshape(-1,3));shutil.copy2(base/(i+'-texture.jpg'),out/(i+'-texture.jpg'))
 rows.append({'sourceId':i,'vertices':len(u),'triangles':len(f),'before':len(F),'silhouetteAndColorGate':int(keep.sum()),'componentGate':len(f)});print(rows[-1],flush=True)
rep={'source':r['source'],'fitReferenceMaps':r['fitReferenceMaps'],'reservedReferenceMaps':r['reservedReferenceMaps'],'minimumSourceVotes':3,'sourceSilhouetteMarginPixels':7,'initialTriangles':r['candidateTriangles'],'candidateTriangles':sum(q['triangles'] for q in rows),'sources':rows,'limits':'Source alpha and modeled silhouette, at least three source votes, exclude whenever any valid source projects inside existing modeled silhouette. Components >25 triangles, height and horizontal span >=5m. Still actual depth front surfaces, independent render selection required.'}
(out/'report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
