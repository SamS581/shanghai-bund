"""Replace only old far Gaussian records supported by actual tower
silhouette across separated training poses (or very close to new geometry).
Do not remove nearby skyline merely because it is in a broad cylinder."""
import json,shutil
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.spatial import cKDTree
cv2.setNumThreads(1)
base=Path('pearl-browser-318/all-modes');out=Path('pearl-overlay-319-private');out.mkdir(exist_ok=True);fs=out/'Full-scene';fs.mkdir(exist_ok=True)
m=json.load(open(base/'Full-scene/scene-manifest.json'));L=m['pearlLandmark'];L['preciseClip']=True;t=next(t for t in m['splat']['tiles'] if t['id']=='shared-far');O=np.array(t['originM']);axis=np.array(L['axisXZ']);mesh=np.load('pearl-313/pearl-model.npz');tree=cKDTree(mesh['vertices']);rows=L['projectionByVariant']['dusk']['sources'];source=[]
for q in rows:
 dep=np.asarray(Image.open(base/'Full-scene'/q['depthFile']).convert('RGBA'));mask=cv2.dilate(np.uint8(dep[:,:,3]>200),np.ones((11,11),np.uint8));source.append((q,mask))
report={};masks={}
for mode in ['dusk','day','night']:
 file=t['file'] if mode=='dusk' else m['lightingVariants'][mode]['farFile']
 with open(base/'Full-scene'/file,'rb') as f:
  h=[]
  while True:
   s=f.readline().decode().strip();h.append(s)
   if s=='end_header':break
  n=int(next(s.split()[-1] for s in h if s.startswith('element vertex ')));cols=[s for s in h if s.startswith('property ')];A=np.fromfile(f,'<f4').reshape(n,len(cols))
 P=A[:,:3]+O;r=np.linalg.norm(P[:,[0,2]]-axis,axis=1);ids=np.flatnonzero((P[:,1]>=72)&(P[:,1]<510)&(r<115));Q=P[ids];vote=np.zeros(len(ids),'u1');vis=vote.copy()
 for q,mask in source:
  R=np.array(q['rotationWorldToCamera']);T=np.array(q['translationLocal']);K=np.array(q['intrinsicsNormalized']);H,W=mask.shape;pc=(Q-O)@R.T+T;z=pc[:,2];u=np.rint((pc[:,0]/z*K[0]+K[2])*W-.5).astype(int);v=np.rint((pc[:,1]/z*K[1]+K[3])*H-.5).astype(int);ok=(z>0)&(u>=0)&(u<W)&(v>=0)&(v<H);vis+=ok;vote[ok]+=mask[v[ok],u[ok]]
 ratio=vote/np.maximum(vis,1);gap=tree.query(Q,workers=2)[0];# strict silhouette support or confirmed near duplicate
 badLocal=((vote>=9)&(ratio>=.68)&(vis>=12)&((Q[:,1]>=150)|(r[ids]<65)))|((gap<5.5)&(Q[:,1]>=84))
 bad=np.zeros(n,bool);bad[ids[badLocal]]=True
 maskfile=f'pearl-far-{mode}-319-keep.bin';(fs/maskfile).write_bytes((~bad).astype('u1').tobytes());masks[mode]={'sourceFile':file,'file':maskfile,'kept':int((~bad).sum())};report[mode]={'original':n,'spatialCandidates':len(ids),'removed':int(bad.sum()),'kept':int((~bad).sum()),'nearDuplicateCandidates':int((gap<5.5).sum()),'silhouetteSupportedCandidates':int(((vote>=9)&(ratio>=.68)&(vis>=12)).sum())}
t['pearlDuskKeepMask']=masks['dusk']['file'];t['pearlDuskKeptPoints']=masks['dusk']['kept'];t['pearlModeMasks']={k:v for k,v in masks.items() if k!='dusk'}
# Keep all other overlay assets (color sources, mesh), not old mask duplicates.
for f in Path('pearl-overlay-318-private/Full-scene').iterdir():
 if f.name!='scene-manifest.json' and not f.name.endswith('keep.bin'):shutil.copyfile(f,fs/f.name)
m['version']='0.319-candidate';(fs/'scene-manifest.json').write_text(json.dumps(m,separators=(',',':')))
report['limits']='Training-only cross-view tower silhouette voting; 11px dilated support; >=9/16 votes and >=68% visible agreement, or within 5.5m actual mesh. No holdout data. Shader ray-profile clip must still undergo actual rendering.';(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
