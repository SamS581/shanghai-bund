"""Pair two source-identified roadside trunk axes with conservative supported leaves.
Trunks are modeled, not scanned; lower base inferred from mapped terrain.
"""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image
J=Path('quality-pilot-387/journey-expansion-1493');B=J/'signal-south-roadside-wide-1762';A=J/'signal-south-roadside-canopy-1762';O=J/'signal-south-rooted-trees-1763';O.mkdir(exist_ok=True)
a=json.load(open(B/'foliage-camera-public.json'));cams={x['row']:x for x in a['views']};train=a['train'];roots=json.load(open(A/'south-root-audit-private.json'))
# Distinctive paired white-barked tree clusters seen from three separated training positions.
# Approximate centers of the visible fork (vertical error may include occlusion).
marks={'B':{67:[478,539],73:[645,598],77:[906,620]},'A':{73:[482,566],77:[695,592],81:[851,568]}}
# Reserve evaluation only: horizontal trunk center at predicted visible height. 62 is occluded by stair wall.
reserveX={'B':{69:509,70:545},'A':{69:418,70:426}}
def project(i,v):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=v-C;z=d@f;return np.stack([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z],-1)
D=np.load(A/'supported-canopy-private.npz');P=D['P'];out={'limits':'Two approximate tree trunk axes fitted from three native training views each. Reserved horizontal stem-center residual, not exact fork/root survey. Base from scene terrain; no existing elevated object within 4m. Crown restricted to supported voxels near each trunk, with >=4 source votes and <=1.5m from cross-reference stereo. Model branches and individual leaves inferred; no scene change.','treeRecords':[]}
for name in ['B','A']:
 m=marks[name];p=least_squares(lambda x:np.concatenate([project(i,x)-uv for i,uv in m.items()]),[215,-1,585],loss='soft_l1',f_scale=2).x
 xz=p[[0,2]];aud=roots[name];assert np.linalg.norm(xz-aud['rootXZ'])<.05 and not aud['nearElevatedGeometry'];assert all(q['object']=='1656 continuous graded mapped terrain' for q in aud['rays'])
 grade=float(np.median([q['y']for q in aud['rays']]))
 q=P[(np.linalg.norm(P[:,[0,2]]-xz,axis=1)<4.1)&(P[:,1]>.6)&(D['votes']>=4)&(D['distanceToPatch']<1.5)]
 assert len(q)>150
 colors=[]
 for i in train:
  im=np.asarray(Image.open(B/f'source{i}-foliage-private.jpg').convert('RGB'));mask=np.asarray(Image.open(A/f'mask-{i}-private.png'))>0;uv=np.rint(project(i,q)).astype(int);ok=(uv[:,0]>=0)&(uv[:,0]<1100)&(uv[:,1]>=0)&(uv[:,1]<850);idx=np.flatnonzero(ok);idx=idx[mask[uv[idx,1],uv[idx,0]]];colors.extend(im[uv[idx,1],uv[idx,0]].tolist())
 rgb=np.array(colors);palette=np.percentile(rgb,[15,35,55,75,90],axis=0)/255
 out['treeRecords'].append({'name':name,'forkApproxXYZ':p.tolist(),'groundY':grade,'trainingMarks':m,'trainingResidualPx':[float(np.linalg.norm(project(i,p)-uv))for i,uv in m.items()],'reserveHorizontalCenterResidualPx':{i:float(abs(project(i,p)[0]-x))for i,x in reserveX[name].items()},'supportedVoxelCount':len(q),'boundsXYZ':[q.min(0).tolist(),q.max(0).tolist()],'sourcePaletteSRGB':palette.tolist(),'leafSupportPrivateFile':f'tree-{name}-support-private.npz'})
 np.savez_compressed(O/f'tree-{name}-support-private.npz',P=q,spacingM=.55,paletteSRGB=palette)
(O/'south-rooted-trees-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
