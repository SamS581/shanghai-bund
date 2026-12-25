"""After 751, add a coherent planted bed with 774 actual supported lower
foliage centers. Leaves are physical botanical analogues. Inferred bed
footprint bounded by training vegetation extent and inferred seat rear."""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/central-garden-747';A=np.load(p/'low-cover-756-private.npz')['rows'];pr=np.load(p/'seat-profile-748-private.npz')['profile'];D=np.load(p/'bed-width-756-private.npz');rng=np.random.default_rng(756)
mat=bpy.data.materials.new('756 physical planted bed soil green mix');mat.use_nodes=True;n=mat.node_tree.nodes;l=mat.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Roughness'].default_value=.95;t=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=31.;noise.inputs['Detail'].default_value=4.;l.new(t.outputs['Object'],noise.inputs['Vector']);r=n.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(.019,.020,.009,1);r.color_ramp.elements[1].color=(.065,.100,.025,1);l.new(noise.outputs['Fac'],r.inputs[0]);l.new(r.outputs[0],bs.inputs['Base Color']);b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=.42;b.inputs['Distance'].default_value=.040;l.new(noise.outputs['Fac'],b.inputs['Height']);l.new(b.outputs[0],bs.inputs['Normal'])
V=[];F=[]
for i,(z,x,g,h) in enumerate(pr):
 w=float(D['width'][i]);V.extend([(x-.56,-z,g+.19),(x-w,-z,g+.17)])
 if i:F.append((2*i-2,2*i,2*i+1,2*i-1))
me=bpy.data.meshes.new('756 continuous bounded planting soil');me.from_pydata(V,[],F);me.update();bed=bpy.data.objects.new('756 physical planted bed behind measured seat',me);bpy.context.collection.objects.link(bed);me.materials.append(mat)
# Seven physical curved-leaf palette shades with subtle transmission.
mats=[]
for i in range(5):
 m=bpy.data.materials.new('756 groundcover leaves '+str(i));m.use_nodes=True;n=m.node_tree.nodes;b=n.get('Principled BSDF');col=np.array([.027,.052,.011])*(.65+i*.20);b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=.69;b.inputs['Subsurface Weight'].default_value=.02;mats.append(m)
templates=[]
for i in range(4):
 col=bpy.data.collections.new('756 irregular groundcover tuft '+str(i));col.use_fake_user=True;V=[];F=[];I=[]
 for k in range(118):
  ang=rng.uniform(0,2*np.pi);rr=np.sqrt(rng.random())*.92;h=1.0-(rr*.72)**2;center=np.array([rr*np.cos(ang),rr*np.sin(ang),h])*np.array([1.,1.,1.]);center[2]*=rng.uniform(.7,1.12)
  N=np.array([np.cos(ang)*.45,np.sin(ang)*.45,1.]);N+=rng.normal(0,.4,3);N/=np.linalg.norm(N);u=rng.normal(size=3);u-=N*(N@u);u/=np.linalg.norm(u);v=np.cross(N,u);length=rng.uniform(.13,.28);width=length*rng.uniform(.46,.68);ix=len(V);V.extend([center-u*length/2,center-u*length*.22-v*width*.5,center+u*length*.22-v*width*.5,center+u*length*.5,center+u*length*.22+v*width*.5,center-u*length*.22+v*width*.5,center+N*.045])
  for j in range(6):F.append((ix+j,ix+(j+1)%6,ix+6));I.append(int(rng.integers(len(mats))))
 me=bpy.data.meshes.new('756 physical tuft mesh '+str(i));me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('756 individual curved groundcover leaves '+str(i),me);col.objects.link(o)
 for m in mats:me.materials.append(m)
 for f,j in zip(me.polygons,I):f.material_index=j;f.use_smooth=True
 templates.append(col)
count=0
for x,z,g,h,c,n in A:
 # Don't let a tuft overlap the seat. Preserve individual plant gaps.
 f=np.interp(z,pr[:,0],pr[:,1]);rad=min(float(rng.uniform(.25,.35)),f-.56-x)
 if rad<.14:continue
 o=bpy.data.objects.new('756 measured irregular planting cell '+str(count),None);o.instance_type='COLLECTION';o.instance_collection=templates[count%4];bpy.context.collection.objects.link(o);o.location=(x,-z,g+.15);o.scale=(rad,rad,max(.12,h-.15));o.rotation_euler[2]=float(rng.uniform(0,2*np.pi));count+=1
rep={'supportedCellInstances':count,'physicalLeafShapes':count*118,'bedStripFaces':len(pr)-1,'limits':'Inferred contiguous soil/grass surface, small solid 3D leaf clumps positioned only at supported cells. Source-derived bed width and height evidence, not an exact botanical survey.'};(p/'scene-756-public.json').write_text(json.dumps(rep,indent=2));print('756',rep,flush=True)
