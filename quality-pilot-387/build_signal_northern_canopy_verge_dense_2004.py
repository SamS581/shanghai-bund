"""Public mapped tree-row scenic pilot with photo-confirmed foliage and actual
terrain support. Re-use the existing physical tree meshes as decimated shared
LOD assets, preserving source scene meshes and navigation geometry.
Tree count/height are inferred rather than surveyed.
© OpenStreetMap contributors ODbL 1.0."""
import bpy,numpy as np,json
from mathutils import Vector,Matrix
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 Q=json.load(open(R/'northern-canopy-verge-actual-support-private.json'))['accepted'];s=bpy.context.scene
 variants={}
 for letter in ('A','B'):
  branch=bpy.data.objects[f'1820 connected tree {letter} branches'];leaf=bpy.data.objects[f'1820 irregular tree {letter} lobed leaf sprays'];B=np.array([tuple(branch.matrix_world@Vector(v))for v in branch.bound_box]);L=np.array([tuple(leaf.matrix_world@Vector(v))for v in leaf.bound_box]);base=np.r_[B[:,:2].mean(0),B[:,2].min()];canopyCenter=(L[:,2].max()+L[:,2].min())*.5-base[2];fullHeight=max(B[:,2].max(),L[:,2].max())-base[2];parts=[]
  for part,src,limit in [('branch',branch,1400),('leaf',leaf,42000)]:
   # New mesh only; source high-res tree data never modified.
   ob=src.copy();ob.data=src.data.copy();ob.name=f'2004 source verge dense foliage LOD {letter} {part} seed';s.collection.objects.link(ob)
   bpy.context.view_layer.objects.active=ob;ob.select_set(True);mod=ob.modifiers.new('Distant silhouette LOD','DECIMATE');mod.ratio=min(1.,limit/max(1,len(ob.data.polygons)));bpy.ops.object.modifier_apply(modifier=mod.name);ob.select_set(False)
   mesh=ob.data;mesh.use_fake_user=True;srcM=src.matrix_world.copy();faces=len(mesh.polygons);bpy.data.objects.remove(ob,do_unlink=True);parts.append((part,mesh,srcM,faces))
  variants[letter]=dict(parts=parts,base=base,canopyCenter=canopyCenter,height=fullHeight)
 created=[]
 for i,q in enumerate(Q):
  letter=('A','B')[i%2];v=variants[letter];target=np.array(q['ground']);rng=np.random.default_rng(411+i);horizontal=float(rng.uniform(.68,.86));vertical=min(q['canopyCenterHeightM']/v['canopyCenter'],23./v['height']);angle=float(rng.uniform(-np.pi,np.pi));M=Matrix.Translation(Vector(target+[0,0,-.12]))@Matrix.Rotation(angle,4,'Z')@Matrix.Diagonal((horizontal,horizontal,vertical,1.))@Matrix.Translation(Vector(-v['base']))
  parts=[]
  for part,mesh,srcM,faces in v['parts']:
   ob=bpy.data.objects.new(f'2004 source canopy dense verge foliage {i:02} {part}',mesh);s.collection.objects.link(ob);ob.matrix_world=M@srcM;parts.append(faces)
  created.append(dict(index=i,publicOSMWay=q['publicOSMWay'],canopyCenterHeightM=float(v['canopyCenter']*vertical),totalHeightM=float(v['height']*vertical),geometryFaces=sum(parts),reserveGreen=q['medianReserveGreen']))
 out=dict(instances=len(created),distinctMeshCount=sum(len(v['parts'])for v in variants.values()),totalInstancedFaces=sum(q['geometryFaces']for q in created),trees=created,limits='Shared decimated physical tree meshes; map/foliage-confirmed candidate row locations, actual existing ground supports, inferred tree height/shape, capped at 23m. Scenic only.')
 print(json.dumps(out),flush=True);return out
