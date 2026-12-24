"""Prepare private night mesh candidate in exact selected release. Only
night far layer changes. Day and dusk retain existing geometry/materials.
Do not publish private projection metadata or source assets."""
from pathlib import Path
import os,shutil,zipfile,json,struct,numpy as np,cv2
from scipy.spatial import cKDTree
from PIL import Image
root=Path('release348');selected=Path('release354');src=Path('night-projection-356');out=Path('night-upper-browser-357');out.mkdir(exist_ok=True);cv2.setNumThreads(1)
if not selected.exists():
 shutil.copytree(root,selected,copy_function=os.link)
 with zipfile.ZipFile('release-paving-update/Bund-v0.354-Cumulative-Update-for-v0.292.zip') as z:
  for n in z.namelist():
   p=selected/n;p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.replace');q.write_bytes(z.read(n));q.replace(p)
for variant in ['baseline','candidate']:
 p=out/variant
 if not p.exists():shutil.copytree(selected,p,copy_function=os.link)
fs=out/'candidate/Full-scene';m=json.load(open(selected/'Full-scene/scene-manifest.json'));u=m['upperLandmarks'];t=next(t for t in m['splat']['tiles'] if t['id']=='shared-far');O=np.array(t['originM']);night=m['lightingVariants']['night']['farFile'];data=np.load(src/'model-private.npz');P=data['vertices'];F=data['triangles'];rgb=data['rgb'];G=data['group'];projection=json.load(open(src/'projection-private.json'))
# The variant color file has the same tested vertex order/geometry as dusk.
b=(selected/'Full-scene'/u['file']).read_bytes();n,k=struct.unpack('<II',b[:8]);assert n==len(P) and k==F.size;assert np.array_equal(np.frombuffer(b,'<f4',n*3,8).reshape(n,3),P);assert np.array_equal(np.frombuffer(b,'<u4',k,8+24*n).reshape(-1,3),F)
name='upper-towers-night-357-color.bin';(fs/name).write_bytes(rgb.astype('<f4').tobytes());u['colorFiles']={'nightCyan':name};u['projectionByVariant']={'nightCyan':projection};u['modes']=['dusk','night']
for s in projection['sources']:
 for key in ['colorFile','depthFile']:shutil.copyfile(src/s[key],fs/s[key])
# Exact source-specific night PLY clipping; use local coherent-surface proximity
# plus multi-view texture silhouette votes; preserve all unrelated splats.
with open(selected/'Full-scene'/night,'rb') as f:
 h=[]
 while True:
  row=f.readline().decode('ascii').strip();h.append(row)
  if row=='end_header':break
 n=int(next(q.split()[-1] for q in h if q.startswith('element vertex ')));cols=[q for q in h if q.startswith('property ')];assert all(q.split()[1]=='float' for q in cols);A=np.fromfile(f,'<f4').reshape(n,len(cols))
W=A[:,:3]+O;axes=np.array([q['axisXZ'] for q in u['axes']]);bottoms=np.array([q['minY'] for q in u['axes']]);tops=np.array([q['maxY'] for q in u['axes']]);r=np.linalg.norm(W[:,None,[0,2]]-axes[None],axis=2);g=np.argmin(r,1);nr=r[np.arange(n),g];ids=np.flatnonzero((nr<120)&(W[:,1]>bottoms[g]-2)&(W[:,1]<tops[g]+35));Q=W[ids];vote=np.zeros(len(Q),'u1');vis=vote.copy()
for s in projection['sources']:
 a=np.array(Image.open(src/s['depthFile']).convert('RGBA'));H,WW=a.shape[:2];mask=cv2.dilate(np.uint8(a[:,:,3]>200),np.ones((7,7),np.uint8));R=np.array(s['rotationWorldToCamera']);T=np.array(s['translationLocal']);K=np.array(s['intrinsicsNormalized']);pc=(Q-O)@R.T+T;z=pc[:,2];x=np.rint((pc[:,0]/z*K[0]+K[2])*WW-.5).astype(int);y=np.rint((pc[:,1]/z*K[1]+K[3])*H-.5).astype(int);ok=(z>0)&(x>=0)&(x<WW)&(y>=0)&(y<H);vis+=ok;vote[ok]+=mask[y[ok],x[ok]]
gap=cKDTree(P).query(Q,workers=2)[0];remove=((vote>=3)&(vote/np.maximum(vis,1)>.55)&(gap<38))|(gap<7);keep=np.ones(n,bool);keep[ids[remove]]=False;mf='upper-towers-night-357-keep.bin';(fs/mf).write_bytes(keep.astype('u1').tobytes());t.setdefault('pearlModeMasks',{})['night']={'sourceFile':night,'file':mf,'kept':int(keep.sum())};m['version']='0.357-candidate';tmp=fs/'manifest.tmp';tmp.write_text(json.dumps(m,separators=(',',':')));tmp.replace(fs/'scene-manifest.json')
report={'nightSourcePoints':n,'eligible':len(ids),'removed':int(remove.sum()),'kept':int(keep.sum()),'vertices':len(P),'sameGeometryAsDusk':True,'limits':'Candidate only; independently tested CPU projection mixed due real changing illumination. Full actual browser tests required. Private owner assets stay private.'};(out/'setup-report.json').write_text(json.dumps(report,indent=2));print(report)
