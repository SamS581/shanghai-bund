"""Supplement the representative curb planters with physically modeled dense
red flower/leaf clusters, source appearance only, no measured species claim."""
import bpy,numpy as np,math,json
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;ob=s.objects['1992 source-informed corrected white curb flower planters'];me=ob.data;q=json.load(open(O/'lower-plaza-corrected-planters-build-public.json'));count=q['placedCount'];assert len(me.polygons)%count==0;facesPer=len(me.polygons)//count
f=np.load(O/'lower-plaza-curb-fit-private.npz');F=f['axis'];N=f['normal'];up=np.array([0.,1.,0.]);rng=np.random.default_rng(1993)
def w(p):return Vector((p[0],-p[2],p[1]))
def mat(name,rgb,leaf=False):
 m=bpy.data.materials.new('1993 planter '+name);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');rgb=np.array(rgb)/255;rgb=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=.65
 t=n.new('ShaderNodeBsdfTranslucent');t.inputs['Color'].default_value=(*rgb,1);mix=n.new('ShaderNodeMixShader');mix.inputs[0].default_value=.15 if not leaf else .12;l.new(b.outputs[0],mix.inputs[1]);l.new(t.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],n.get('Material Output').inputs[0]);return m
mats=[mat('bright crimson petals',[225,35,48]),mat('warm rose petals',[240,60,79]),mat('dark magenta petals',[173,24,52]),mat('green leaves',[70,105,36],True),mat('deep green leaves',[44,76,27],True)]
V=[];faces=[];mi=[]
def add(c,pts,fs,k):
 base=len(V);V.extend([w(c+F*x+N*z+up*y)for x,z,y in pts]);faces.extend(tuple(base+j for j in face)for face in fs);mi.extend([k]*len(fs))
for i in range(count):
 ids=set(j for poly in me.polygons[i*facesPer:(i+1)*facesPer] for j in poly.vertices);p=np.array([ob.matrix_world@me.vertices[j].co for j in ids]);p=p[:,[0,2,1]]*np.array([1,1,-1]);lo=p.min(0);hi=p.max(0);base=(lo+hi)/2;base[1]=lo[1]-.015
 for j in range(220):
  x=rng.uniform(-.67,.67);z=rng.uniform(-.24,.24);y=.64+rng.uniform(.0,.16);a=rng.uniform(.035,.075);theta=rng.uniform(0,2*np.pi);u=np.array([np.cos(theta),np.sin(theta),0]);v=np.array([-np.sin(theta),np.cos(theta),0]);p=np.array([x,z,y]);pts=[p-u*a,p+v*a*.4,p+u*a,p-v*a*.4,p+[0,0,.012]];add(base,pts,[(0,1,4),(1,2,4),(2,3,4),(3,0,4)],int(rng.integers(3,5)))
 for j in range(180):
  x=rng.uniform(-.67,.67);z=rng.uniform(-.25,.25);y=.68+rng.uniform(.0,.17);a=rng.uniform(.036,.065);p=np.array([x,z,y]);phase=rng.uniform(0,2*np.pi);pts=[p+np.array([0,0,-.008])]
  for k,t in enumerate(np.linspace(0,2*np.pi,10,endpoint=False)+phase):
   rad=a if k%2==0 else a*.55;pts.append(p+np.array([rad*np.cos(t),rad*np.sin(t),rng.uniform(0,.016)]))
  add(base,pts,[(0,k+1,(k+1)%10+1)for k in range(10)],int(rng.integers(0,3)))
mesh=bpy.data.meshes.new('1993 dense representative floral foliage');mesh.from_pydata(V,[],faces);mesh.update();a=bpy.data.objects.new('1993 source-inspired dense red planter flowers',mesh);s.collection.objects.link(a)
for m in mats:mesh.materials.append(m)
mesh.polygons.foreach_set('material_index',np.array(mi,dtype=np.int32))
(O/'curb-planter-flower-detail-public.json').write_text(json.dumps({'limits':'Representative red flowers and small leaf clusters inspired by training photo planter fill; physical translucent/diffuse petal geometry, no exact species identification.','planters':count,'newLeafShapes':220*count,'newFlowerShapes':180*count,'newFaces':len(faces)},indent=2))
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-curb-flower-detail-1993-trial.blend'))
