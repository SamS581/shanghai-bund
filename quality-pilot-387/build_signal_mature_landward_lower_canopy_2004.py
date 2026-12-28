"""Conservative candidate for lower mature foliage visible in six training
sources but absent in actual current scene. Bounded near grounded inferred
trunks and existing foliage; six-view agreement, preserved existing canopy.
Model individual leaf cards only, no claim of exact branch scan."""
import bpy,numpy as np,json,sys,hashlib,os
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'mature-landward-lower-canopy-trial-private.npz');s=bpy.context.scene;mode=sys.argv[-1];rng=np.random.default_rng(1024);p=Q['points'];sel=(Q['vegVotes']==6)&(Q['neutralVotes']==0)&(Q['existingDistance']<2.4)&(p[:,1]<10.8)&(p[:,1]>1.0);p=p[sel];assert len(p)>1000
# Sparse randomized folded leaves, bounded to supported voxel centers. Existing
# physically shaded mature-leaf palette; no image pasted onto canopy billboard.
density=int(os.environ.get('BUND_CANOPY_BLADES_PER_CELL','5'));assert density in (5,8,10);N=min(len(p),12500);p=p[rng.choice(len(p),N,replace=False)];obj=bpy.data.objects['1675 observed mature roadside canopy hull foliage'];mats=[m for m in obj.data.materials if m and m.use_nodes];assert len(mats)>0
V=[];F=[];MI=[]
for q in p:
 center=np.array([q[0],-q[2],q[1]])
 for _ in range(density):
  c=center+rng.uniform(-.16,.16,3);u=rng.normal(size=3);u[2]*=.55;u/=np.linalg.norm(u);v=np.cross(u,rng.normal(size=3));v/=max(np.linalg.norm(v),1e-8);n=np.cross(u,v);w=float(rng.uniform(.075,.17));l=float(rng.uniform(.10,.24));k=len(V);V.extend([tuple(c-u*l*.5),tuple(c+v*w*.5),tuple(c+u*l*.5),tuple(c-v*w*.5),tuple(c+n*w*.09)]);F.extend([(k,k+1,k+4),(k+1,k+2,k+4),(k+2,k+3,k+4),(k+3,k,k+4)]);i=int(rng.integers(len(mats)));MI.extend([i]*4)
mesh=bpy.data.meshes.new('2004 six-view lower mature canopy individual leaf fill');mesh.from_pydata(V,[],F);mesh.update();ob=bpy.data.objects.new('2004 source-supported lower mature canopy leaf fill',mesh);s.collection.objects.link(ob)
for mat in mats:mesh.materials.append(mat)
mesh.polygons.foreach_set('material_index',np.array(MI,np.int32));rep={'mode':mode,'sourceSupportedCandidateCenters':int(sel.sum()),'sampledCenters':N,'addedLeafBlades':N*density,'bladesPerCell':density,'faces':len(F),'existingGeometryUnchanged':True,'geometrySHA256':hashlib.sha256(np.array(V,dtype='<f4').tobytes()+np.array(F,dtype='<i4').tobytes()).hexdigest(),'limits':'Six-view silhouette agreement, near existing foliage/grounded inferred trunks. Sparse physically modeled folded blades using prior licensed source-informed mature tree palette; not precise measured leaf/branch depths.'};print(rep,flush=True);(R/f'mature-landward-lower-canopy-build-{mode}{"-dense" if density!=5 else ""}-public.json').write_text(json.dumps(rep,indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-mature-lower-canopy-fill{"-dense" if density!=5 else ""}-2004-trial.blend'),compress=False)
