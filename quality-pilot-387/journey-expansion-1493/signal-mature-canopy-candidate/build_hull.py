"""Uses only saved training masks/patch support; reserves never influence voxel selection."""
import numpy as np,json
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import label
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;J=D.parent
P=J/'signal-tower-daylight-candidate-1709/geometry-recovery-private';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];train=[55,58,62,65,68]
def unit(a):return a/np.linalg.norm(a)
def basis(c):
 f=unit(np.array([153.,16.,500.])-c);r=unit(np.cross(f,[0,1.,0]));u=np.cross(r,f);return f,r,u
def project(c,q,W=750,H=550,F=430):
 f,r,u=basis(c);p=np.asarray(q)-c;return np.stack([W/2-.5+F*p@r/(p@f),H/2-.5-F*p@u/(p@f)],-1)
masks={i:np.asarray(Image.open(D/f'crown-mask-{i}-private.png'))>0 for i in train+[69]}
Q=np.load(D/'canopy-depth-patch-support-private.npz');pts=Q['P'];REF=Q['ref']
# Distinct reference camera agreement within 2.5m; don't permit support from same sweep only.
tree=cKDTree(pts)
good=np.array([any(REF[j]!=REF[i] for j in tree.query_ball_point(p,2.5))for i,p in enumerate(pts)])
p=pts[good];print('cross-ref points',len(p),'bounds',p.min(0),p.max(0))
# Voxel centers at 0.70m; use ≥3 actual masks, only within 2.6m of supported patches.
dx=.70;lo=np.floor((p.min(0)-3)/dx)*dx;hi=np.ceil((p.max(0)+3)/dx)*dx
xx,yy,zz=np.meshgrid(*[np.arange(a,b+dx*.25,dx)for a,b in zip(lo,hi)],indexing='ij');shape=xx.shape;xyz=np.stack([xx,yy,zz],-1).reshape(-1,3)
dist,ind=cKDTree(p).query(xyz);v=np.zeros(len(xyz),np.uint8)
for i in train:
 uv=np.rint(project(C[i],xyz)).astype(int);x,y=uv.T;m=(x>=0)&(x<750)&(y>=0)&(y<550);valid=np.flatnonzero(m);v[valid]+=masks[i][y[valid],x[valid]]
keep=(dist<=2.6)&(v>=3)
# Tiny isolated groups represent weak support; retain only 8+ six-connected voxels.
cc,num=label(keep.reshape(shape));counts=np.bincount(cc.ravel());keep&=(counts[cc.ravel()]>=8)&(cc.ravel()>0)
points=xyz[keep];votes=v[keep];ds=dist[keep];np.savez_compressed(D/'mature-canopy-supported-voxels-private.npz',P=points,spacingM=dx,votes=votes,distanceToPatch=ds,patchPoints=p,patchRef=REF[good])
# Occupancy boundary mesh, not foliage; explicitly optional geometric extent only. 
idx=np.argwhere(keep.reshape(shape));occupied={tuple(q) for q in idx}
faces=[((-1,0,0),[(0,0,0),(0,0,1),(0,1,1),(0,1,0)]),((1,0,0),[(1,0,0),(1,1,0),(1,1,1),(1,0,1)]),((0,-1,0),[(0,0,0),(1,0,0),(1,0,1),(0,0,1)]),((0,1,0),[(0,1,0),(0,1,1),(1,1,1),(1,1,0)]),((0,0,-1),[(0,0,0),(0,1,0),(1,1,0),(1,0,0)]),((0,0,1),[(0,0,1),(1,0,1),(1,1,1),(0,1,1)])]
V=[];F=[];vm={}
for q in idx:
 for side,verts in faces:
  if tuple(q+side) in occupied:continue
  a=[]
  for j in verts:
   k=tuple(q+j)
   if k not in vm:vm[k]=len(V);V.append(lo+(np.array(k)-.5)*dx)
   a.append(vm[k])
  F.extend([(a[0],a[1],a[2]),(a[0],a[2],a[3])])
V=np.array(V,np.float32);F=np.array(F,np.int32)
np.savez_compressed(D/'mature-canopy-voxel-envelope-unselected.npz',V=V,F=F,M=np.zeros(len(F),np.int16),UV=V[F][:,:,[0,2]])
# rasterize occupied cubes by projected 8-corner convex hull; this is actual geometry silhouette, no Blender.
from scipy.spatial import ConvexHull
def maskproj(c,W,H,Foc):
 im=Image.new('L',(W,H));draw=ImageDraw.Draw(im)
 corner=np.array([[a,b,c]for a in [-.5,.5]for b in [-.5,.5]for c in [-.5,.5]])*dx
 for q in points:
  uv=project(c,q+corner,W,H,Foc);k=ConvexHull(uv).vertices;draw.polygon([tuple(v)for v in uv[k]],fill=255)
 return np.asarray(im)>0
rows={x['id']:x for x in json.load(open(P/'journey-registered-poses-1505-private.json'))};C2=np.array(rows['2248926842645933']['candidateCameraLocalM'])
rp=[[535,414],[545,407],[556,413],[568,400],[580,395],[592,399],[604,395],[615,399],[628,395],[640,402],[651,408],[663,410],[674,415],[685,417],[696,412],[708,409],[720,415],[730,419],[742,425],[753,434],[755,440],[747,446],[733,445],[718,448],[705,446],[690,444],[675,445],[660,447],[645,445],[629,443],[613,447],[597,444],[581,444],[566,439],[553,435],[541,428]]
im=Image.new('L',(800,650));ImageDraw.Draw(im).polygon([tuple(q)for q in rp],fill=255);m=np.asarray(im)>0
src=np.asarray(Image.open(P/'reserve-2-private.jpg').convert('RGB'));R,G,B=src.transpose(2,0,1).astype(float);m&=(G<105)&(R<90)&(B<85)&(G>=B*.84)&(G>=R*.87)
def check(name,mask,pred,src):
 inter=mask&pred;rgb=np.asarray(src).copy();rgb[mask]=(.6*rgb[mask]+.4*np.array([32,230,32])).astype(np.uint8);rgb[pred]=(.55*rgb[pred]+.45*np.array([255,128,0])).astype(np.uint8)
 Image.fromarray(rgb).save(D/f'{name}-hull-overlay-private.jpg')
 return dict(observedMaskPixels=int(mask.sum()),projectedPixels=int(pred.sum()),overlapPixels=int(inter.sum()),precision=float(inter.sum()/max(pred.sum(),1)),recall=float(inter.sum()/max(mask.sum(),1)),IoU=float(inter.sum()/max((mask|pred).sum(),1)))
eval={}
for i in train+[69]:
 eval[str(i)]=check(str(i),masks[i],maskproj(C[i],750,550,430),Image.open(P/f'capture-{i}-private.jpg').convert('RGB'))
eval['reserve2']=check('reserve2',m,maskproj(C2,800,650,410),src)
out={'description':'Sparse multiview crown volume. No generic crown, full hull, trunk, or walkable claim. 0.70m occupancy only where ≥3 training silhouettes and ≤2.6m from depth patches independently corroborated by different reference sweeps. Reserves not used in masks/depth selection.','training':train,'reserve69':69,'reserve2':'2248926842645933','rawPatchCount':len(pts),'crossReferencePatchCount':len(p),'patchReferenceCounts':{str(i):int(np.sum(REF[good]==i))for i in train},'voxelCount':len(points),'voxelSpacingM':dx,'volumeM3':len(points)*dx**3,'voxelBoundsXYZ':[points.min(0).tolist(),points.max(0).tolist()],'voteCounts':{str(i):int(np.sum(votes==i))for i in [3,4,5]},'distanceSupportM':np.percentile(ds,[0,50,90,100]).tolist(),'meshVertices':len(V),'meshTriangles':len(F),'silhouetteValidation':eval,'limits':'Patch depth is approximate epipolar resized NCC, not dense pixel-exact stereo. Distinct-reference filtering reduces unstable aliases. 3-camera support plus depth bound excludes much of unresolved canopy; keep gaps. Mask outlines hand traced conservatively with dark-green gate. Reserve mask comparison measures only observed dark group; occluded lower leaves not represented. Voxel envelope is diagnostic; do not render as blocky leaf proxy. Terrain/trunks separate and not modeled.'}
(D/'mature-canopy-supported-hull-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
