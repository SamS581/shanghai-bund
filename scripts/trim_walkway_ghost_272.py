"""Conservative low-height static-Gaussian removal where the actual capture
shows walkable pavement or masked moving visitors. Preserve high objects and
planting borders. Only training panoramic semantics are consulted."""
import json,zipfile,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
cv2.setNumThreads(1)
out=Path('walkway-ghost-272');out.mkdir(exist_ok=True);z=zipfile.ZipFile('Bund-Integrated-267-Playable-Preview.zip');m=json.loads(z.read('Full-scene/scene-manifest.json'));r=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));C=np.array(m['splat']['routePointsM']);C=C[np.argsort(C[:,2])];train=[p for p in json.load(open('capture/poses.json'))['poses'] if p['role']=='train'];cam=np.asarray([p['cameraLocalM'] for p in train])
def center(v):return np.interp(v,C[:,2],C[:,0])
def ground(x,z):
 a,b,c=r['ground']['planeYXZ'];y=a*x+b*z+c
 for band in r['ground'].get('planeBands',[]):
  a,b,c=band['planeYXZ'];l,h=band['blendZ'];v=np.clip((z-l)/(h-l),0,1);s=v*v*(3-2*v);y=y*(1-s)+(a*x+b*z+c)*s
 return y
def readply(b):
 e=b.index(b'end_header\n')+len(b'end_header\n');header=b[:e].decode();n=int(next(x.split()[-1] for x in header.splitlines() if x.startswith('element vertex ')));names=[x.split()[-1] for x in header.splitlines() if x.startswith('property float ')];a=np.frombuffer(b[e:],dtype='<f4').reshape(n,len(names));return a,names
rows=[]
for t in m['splat']['tiles']:
 if t['kind']!='near':continue
 a,names=readply(z.read('Full-scene/'+t['file']));P=a[:,[names.index(k) for k in ['x','y','z']]].astype(np.float32)+np.asarray(t['originM'],np.float32);height=P[:,1]-ground(P[:,0],P[:,2]);dx=P[:,0]-center(P[:,2]);scale=np.exp(a[:,[names.index('scale_'+str(i)) for i in range(3)]]).max(1);n=len(P)
 # Only the central walking corridor, with physically plausible vertical
 # height of possible pavement and static ghost fragments. Exclude railing,
 # fixtures at sides, shrubs, tall objects, and actual historic architecture.
 candidate=(dx>-4.75)&(dx<3.3)&(height>-.25)&(height<2.55)&(scale<3.5)
 idx=np.flatnonzero(candidate);S=P[idx];M=len(S);pav=np.zeros(M,np.uint16);dyn=pav.copy();vis=pav.copy();objects=pav.copy()
 if M:
  # Camera positions within 15m of tile and local candidate; test semantics in
  # original equirectangular labels, crude visibility but conservative votes.
  for j in np.flatnonzero((cam[:,2]>S[:,2].min()-26)&(cam[:,2]<S[:,2].max()+26)):
   q=train[j];D=S-cam[j];dist=np.linalg.norm(D,axis=1);good=(dist>1.0)&(dist<25);ii=np.flatnonzero(good)
   if len(ii)==0:continue
   ray=D[ii]@np.asarray(q['rotationCameraToWorld']);dd=np.linalg.norm(ray,axis=-1);lab=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));h,w=lab.shape;u=np.rint((np.arctan2(ray[:,0],-ray[:,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(int)%w;v=np.clip(np.rint((.5-np.arcsin(np.clip(ray[:,1]/dd,-1,1))/np.pi)*h-.5).astype(int),0,h-1);l=lab[v,u];vis[ii]+=1;pav[ii]+=np.isin(l,[0,1,9]);dyn[ii]+=np.isin(l,list(range(11,19)));objects[ii]+=np.isin(l,[2,3,4,5,6,7,8])
 ratio=(pav+dyn)/np.maximum(vis,1);objr=objects/np.maximum(vis,1);hh=height[idx]
 # Flat ground is already rendered by coherent pavement. Floating points
 # above it are removed only where several captured cameras classify the
 # projection as pavement/dynamic rather than as a real static object.
 drop=((vis>=5)&(ratio>.84)&(objr<.12)&(hh<.40))|((vis>=5)&(dyn>=3)&(dyn/np.maximum(vis,1)>.33)&(objr<.22)&(hh<2.4))|((vis>=8)&(ratio>.78)&(objr<.16)&(dyn>=2)&(hh<2.15))
 # Very low floor-only splats should not overdraw the actual common atlas;
 # require high confidence and limited width to avoid changing far surfaces.
 old=np.frombuffer(z.read('Full-scene/'+t['baseKeepMask']),np.uint8).copy() if t.get('baseKeepMask') else np.ones(n,np.uint8);mask=old.copy();mask[idx[drop]]=0;file=t['id']+'-ghost-mask.bin';mask.tofile(out/file);entry={'id':t['id'],'inputPoints':n,'considered':M,'removed':int(old.sum()-mask.sum()),'baseKeepMask':file,'baseKeptPoints':int(mask.sum())}
 if t.get('historicDuskMask'):
  hmask=np.frombuffer(z.read('Full-scene/'+t['historicDuskMask']),np.uint8);assert len(hmask)==n;comb=mask&hmask;file=t['id']+'-historic-ghost-mask.bin';comb.tofile(out/file);entry.update(historicDuskMask=file,historicDuskPoints=int(comb.sum()),additionalRemovedHistoric=int(hmask.sum()-comb.sum()))
 rows.append(entry);print(entry,flush=True)
report={'rows':rows,'totalRemoved':sum(q['removed'] for q in rows),'source':'Actual andreymaznyak Mapillary CC BY-SA 4.0 training masks only','limits':'Central walkable corridor, wider physical bounds and repeated dynamic semantic votes; no source holdouts used. Semantic visibility approximate. Actual browser holdout and walking comparison needed.'};json.dump(report,open(out/'report.json','w'),indent=2)
