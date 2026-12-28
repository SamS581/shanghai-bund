"""Bounded physically rooted foliage trial from a multi-pair stereo cluster.
Only corroborated local hull voxels are used, with inferred fine leaves and
branches (not reconstructed individual twigs). Outside main walking route."""
import bpy,numpy as np,json,math,bmesh
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=np.load(R/'northern-stereo-main-cluster-private.npz');P=D['points'];H=D['voxels'];root=D['rootXZ'];s=bpy.context.scene
G=json.loads((R/'northern-stereo-cluster-root-private.json').read_text());rootrec=min(G,key=lambda x:x['relativeOffsetM']);assert rootrec['hits'][0]['object']=='1656 continuous graded mapped terrain';ground=float(rootrec['hits'][0]['height']);assert 2.0<np.median(P[:,1])-ground<6.
Q=np.load(R/'northern-canopy-training-cameras-private.npz');C=Q['C'];a=C[:-1][:,[0,2]];d=C[1:][:,[0,2]]-a
def pathdist(p):
 x=p[[0,2]];t=np.clip(((x-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-9),0,1);return float(np.min(np.linalg.norm(a+t[:,None]*d-x,axis=1)))
minclear=min(pathdist(v)for v in H);assert minclear>6.0
rng=np.random.default_rng(1997);up=np.array([0.,1.,0.])
def world(p):return (float(p[0]),float(-p[2]),float(p[1]))
leafmats=sorted([m for m in bpy.data.materials if m.name.startswith('1820 broad foliage pigment ')],key=lambda m:m.name);assert len(leafmats)>=6
bark=next(m for m in bpy.data.materials if m.name.startswith('1820 pale mottled mature tree bark'))
twig=next(m for m in bpy.data.materials if m.name.startswith('1820 fine dark olive brown twigs'))
def mesh(name,V,F,materials,ids):
 q=bpy.data.meshes.new(name);q.from_pydata([world(p)for p in V],[],F);q.update();o=bpy.data.objects.new(name,q);s.collection.objects.link(o)
 for m in materials:q.materials.append(m)
 for p,k in zip(q.polygons,ids):p.material_index=int(k)
 return o
# Small irregular branching structure from the inferred grounded root.
V=[];F=[];ids=[]
def tube(a,b,r0,r1,mi):
 v=b-a;length=np.linalg.norm(v)
 if length<.015:return
 v/=length;u=np.cross(v,np.array([1.,0.,0.]))
 if np.linalg.norm(u)<.1:u=np.cross(v,np.array([0.,0.,1.]))
 u/=np.linalg.norm(u);w=np.cross(v,u);k=8;start=len(V)
 for p,r in [(a,r0),(b,r1)]:
  for t in np.linspace(0,2*np.pi,k,endpoint=False):V.append(p+r*(np.cos(t)*u+np.sin(t)*w))
 for t in range(k):F.append((start+t,start+(t+1)%k,start+(t+1)%k+k,start+t+k));ids.append(mi)
 return
base=np.array([root[0],ground,root[1]])
center=np.mean(P,axis=0);trunk=base+(center-base)*.48;trunk[[0,2]]=base[[0,2]]*.72+center[[0,2]]*.28
node=base+(trunk-base)*.52;node[[0,2]]+=rng.normal(0,.075,2)
tube(base,node,.14,.085,0);tube(node,trunk,.085,.055,0)
# Select diverse supported upper-volume targets rather than inventing
# branches beyond the measured crown envelope.
chosen=[int(np.argmax(np.linalg.norm(H-trunk,axis=1)))]
for _ in range(10):
 q=np.min(np.linalg.norm(H[:,None,:]-H[chosen][None,:,:],axis=2),axis=1);chosen.append(int(np.argmax(q)))
for j,k in enumerate(chosen):
 target=H[k];fork=trunk+(target-trunk)*.44;fork[1]+=rng.uniform(.05,.26);mid=trunk+(target-trunk)*.15
 tube(mid,fork,.040,.021,0);tube(fork,target,.021,.007,1)
 close=np.argsort(np.linalg.norm(H-target,axis=1))[:12]
 for k2 in close[::2]:
  tip=H[k2];start=fork+(target-fork)*rng.uniform(.46,.85)
  tube(start,tip,.009,.0028,1)
branch=mesh('1997 source-supported lower canopy cluster inferred rooted branches',V,F,[bark,twig],ids)
# Folded individual leaves, no planar camera-facing cards. Slightly varied
# sizes, odd leaf angles and pigmented physical materials.
V=[];F=[];ids=[];leaves=0
for voxel,col,sup in zip(H,D['colors'],D['support']):
 dark=float(np.clip((col[1]-.045)/.16,0,1));count=int(44+12*(sup>=5))
 for _ in range(count):
  p=voxel+rng.uniform(-.17,.17,3);angle=rng.uniform(0,2*np.pi);u=np.array([np.cos(angle),rng.uniform(-.55,.55),np.sin(angle)]);u/=np.linalg.norm(u)
  n=np.array([rng.normal(0,.55),rng.uniform(.25,1.),rng.normal(0,.55)]);v=np.cross(n,u)
  if np.linalg.norm(v)<.08:continue
  v/=np.linalg.norm(v);n=np.cross(u,v);length=rng.uniform(.045,.115);width=length*rng.uniform(.40,.65);k=len(V)
  V.extend([p-u*length*.5,p-u*length*.19+v*width*.46,p+u*length*.22+v*width*.38,p+u*length*.53,p+u*length*.22-v*width*.38,p-u*length*.19-v*width*.46,p+n*length*.09])
  tint=int(np.clip(round(dark*(len(leafmats)-1)+rng.normal(0,1.8)),0,len(leafmats)-1))
  for j in range(6):F.append((k+j,k+(j+1)%6,k+6));ids.append(tint)
  leaves+=1
foliage=mesh('1997 source-supported lower canopy cluster folded leaf surfaces',V,F,leafmats,ids)
bpy.context.view_layer.update()
rep={'limits':'10 triangulated sparse points from two independent pair groups, 304 local corroborated voxels. Branch/root shape and individual leaves inferred, rooted on actual mapped terrain support, not surveyed tree. No primary walk/collision change.','sparsePoints':len(P),'supportVoxels':len(H),'modeledLeaves':leaves,'leafTriangles':len(foliage.data.polygons),'branchFaces':len(branch.data.polygons),'minRouteDistanceM':minclear,'rootSupportRays':len(G),'rootSupportClass':rootrec['hits'][0]['object'],'canopyExtentM':np.ptp(H,axis=0).tolist()}
(R/'northern-stereo-cluster-trial-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/'signal-dusk-northern-stereo-cluster-1997-trial.blend'))
