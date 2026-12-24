"""Create a reversible dusk-only upper skyline overlay on selected v0.321.
Preserve existing Pearl mask; replace only far records near the coherent
upper geometry with corroborated silhouette support, not entire buildings.
No alternate-light textures or owner source files included."""
import json,shutil
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.spatial import cKDTree
cv2.setNumThreads(1)
base=Path('release321');src=Path('upper-skyline-327');out=Path('upper-overlay-328');out.mkdir(exist_ok=True);fs=out/'Full-scene';fs.mkdir(exist_ok=True)
m=json.load(open(base/'Full-scene/scene-manifest.json'));t=next(t for t in m['splat']['tiles'] if t['id']=='shared-far');O=np.array(t['originM'])
mod=np.load(src/'model.npz');P=mod['vertices'];G=mod['group'];projection=json.load(open(src/'projection.json'));groups=json.load(open('three-towers-320/calibration.json'))['landmarks']
axes=np.array([q['correctedAxisXZ'] for q in groups]);bottoms=np.array([310.,260.,300.]);tops=np.array([q['heightKnot'] for q in groups]);radBottom=[43.,35.,22.];radTop=[31.,35.,2.]
# Exact prior Pearl keep mask from selected release.
prior=np.fromfile(base/'Full-scene'/t['pearlDuskKeepMask'],'u1').astype(bool)
with open(base/'Full-scene'/t['file'],'rb') as f:
 head=[]
 while True:
  h=f.readline().decode('ascii').strip();head.append(h)
  if h=='end_header':break
 n=int(next(h.split()[-1] for h in head if h.startswith('element vertex ')));cols=[h for h in head if h.startswith('property ')];A=np.fromfile(f,'<f4').reshape(n,len(cols))
assert len(prior)==n and prior.sum()==t['pearlDuskKeptPoints']
W=A[:,:3]+O;r=np.linalg.norm(W[:,None,[0,2]]-axes[None,:,:],axis=2);g=np.argmin(r,1);nr=r[np.arange(n),g];eligible=prior&(nr<=120)&(W[:,1]>=bottoms[g]-2)&(W[:,1]<tops[g]+45);ids=np.flatnonzero(eligible);Q=W[ids];vote=np.zeros(len(ids),'u1');vis=vote.copy()
for q in projection['sources']:
 dep=np.asarray(Image.open(src/q['depthFile']).convert('RGBA'));mask=cv2.dilate(np.uint8(dep[:,:,3]>200),np.ones((9,9),np.uint8));H,S=mask.shape;R=np.array(q['rotationWorldToCamera']);T=np.array(q['translationLocal']);K=np.array(q['intrinsicsNormalized']);pc=(Q-O)@R.T+T;z=pc[:,2];u=np.rint((pc[:,0]/z*K[0]+K[2])*S-.5).astype(int);v=np.rint((pc[:,1]/z*K[1]+K[3])*H-.5).astype(int);ok=(z>0)&(u>=0)&(u<S)&(v>=0)&(v<H);vis+=ok;vote[ok]+=mask[v[ok],u[ok]]
gap=cKDTree(P).query(Q,workers=2)[0];ratio=vote/np.maximum(vis,1)
badLocal=((vote>=10)&(ratio>=.65)&(vis>=14))|(gap<6.)
bad=np.zeros(n,bool);bad[ids[badLocal]]=True;keep=prior&~bad
mask='upper-skyline-dusk-328-keep.bin';(fs/mask).write_bytes(keep.astype('u1').tobytes());t['pearlDuskKeepMask']=mask;t['pearlDuskKeptPoints']=int(keep.sum());shutil.copyfile(src/'upper-towers-dusk.bin',fs/'upper-towers-dusk-328.bin')
# Rename source file IDs to separate from any later time-of-day variants.
for r0 in projection['sources']:
 for k in ['colorFile','depthFile']:shutil.copyfile(src/r0[k],fs/r0[k])
m['upperLandmarks']={'file':'upper-towers-dusk-328.bin','default':True,'modes':['dusk'],'mode':'dusk','projection':projection,'axes':[{'axisXZ':axes[i].tolist(),'minY':float(bottoms[i]),'maxY':float(tops[i]),'radiusBottom':radBottom[i],'radiusTop':radTop[i],'spatialExtent':120} for i in range(3)],'limits':'Training-only actual projected colors on calibrated approximate upper meshes. Lower occluded structure remains prior reconstruction; no new day/night geometry.'};m['version']='0.328-candidate'
(fs/'scene-manifest.json').write_text(json.dumps(m,separators=(',',':')))
report={'originalFarPoints':n,'priorPearlKept':int(prior.sum()),'upperCandidates':int(eligible.sum()),'upperRemoved':int(bad.sum()),'combinedKept':int(keep.sum()),'perTower':[{'tower':groups[i]['tower'],'eligible':int((eligible&(g==i)).sum()),'removed':int((bad&(g==i)).sum())} for i in range(3)],'limits':'Preserve previous Pearl mask; training silhouette voting or very near duplicate, clip only calibrated upper region. Actual browser validation required.'};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
