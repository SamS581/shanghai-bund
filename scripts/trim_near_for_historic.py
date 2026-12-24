"""Conditionally replace only existing building splats close to the observed
world facade texture. Keep unknown geometry, roofs and vegetation; output a
separate dusk-only tile candidate so alternate lighting stays intact."""
import numpy as np,json,cv2,struct
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from scipy.spatial import cKDTree
from photoreal_ply import import_ply,export_ply
cv2.setNumThreads(1);out=Path('near-historic-clip');out.mkdir(exist_ok=True);root=Path('historic-consensus-hires-strict');m=json.load(open(root/'manifest.json'));front={q['id']:q for q in json.load(open('historic-daynight/historic-facade-manifest.json'))['rows']};cloud=np.load('historic-static-cloud.npy');building=cloud[(cloud[:,5]==2)&(cloud[:,7]>=1),:3];tree=cKDTree(building)
z=ZipFile('Bund-Integrated-243-Private-Playable-Preview.zip');scene=json.loads(z.read('Full-scene/scene-manifest.json'));report=[]
for t in scene['splat']['tiles']:
 if t['kind']!='near':continue
 i=t['id'];src=out/(i+'.ply');src.write_bytes(z.read('Full-scene/'+t['file']));tmp=out/(i+'.npz');import_ply(src,tmp);f=np.load(tmp);P=f['means']+np.array(t['originM']);removed=np.zeros(len(P),bool);used=[]
 for q in m['rows']:
  r=front[q['id']];c=np.array(r['frontXZ']);u=np.array(r['tangentXZ']);n=np.array(r['eastNormalXZ']);rel=P[:,[0,2]]-c;xx=rel@u;d=rel@n;v=(P[:,1]-r['baseY'])/r['modeledFacadeHeightM'];tex=np.asarray(Image.open(root/q['texture']).convert('RGBA'));H,W=tex.shape[:2]
  U=np.int32((xx/r['widthM']+.5)*W);V=np.int32((1-v)*H);k=(U>=0)&(U<W)&(V>=0)&(V<H)&(abs(d)<3.2);ix=np.flatnonzero(k)
  if not len(ix):continue
  # Erode texture support so uncertain silhouette boundaries stay in prior;
  # candidate only removes splats backed by measured architecture nearby.
  a=cv2.erode(np.uint8(tex[:,:,3]>128),np.ones((7,7),np.uint8));valid=a[V[ix],U[ix]]>0;ix=ix[valid];dist=tree.query(P[ix],workers=3)[0];ix=ix[dist<1.9];removed[ix]=True
  if len(ix):used.append({'facade':q['id'],'points':len(ix)})
 if removed.sum()<25:continue
 keep=~removed;np.uint8(keep).tofile(out/(i+'-historic-keep.bin'));np.savez_compressed(out/(i+'-clip.npz'),**{k:f[k][keep] for k in ['means','scales','quats','opacities','sh']},step=np.array(0));name=i+'-historic-dusk.ply';export_ply(out/(i+'-clip.npz'),out/name);report.append({'id':i,'file':name,'maskFile':i+'-historic-keep.bin','prior':len(P),'points':int(keep.sum()),'removed':int(removed.sum()),'facades':used})
 print(report[-1],flush=True)
json.dump({'rows':report,'limits':'Training-only proximity to real world atlas cells and actual building stereo. Dusk only; optional separate tile binding; no holdout colors used.'},open(out/'report.json','w'),indent=2)
