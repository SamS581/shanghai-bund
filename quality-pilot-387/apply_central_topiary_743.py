"""Replace the implausibly flat hedge silhouette locally at 26 independently
supported low-vegetation centers. Use a physically reconstructed rounded
shrub volume and thousands of small actual 3D leaf shapes per template.
Measured top/elevation and centers constrain placement; shape analogue only.
"""
import bpy,numpy as np,json,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'central-garden-737';D=json.load(open(d/'topiary-740-private.json'));rows=D['rows']
rng=np.random.default_rng(743);centers=np.array([q['centerXZ'] for q in rows]);tops=np.array([q['topY'] for q in rows]);rads=np.array([q['radiusM'] for q in rows])
# Reduce the old rectangular hedge only near measured rounded plant centers.
# Existing source-textured core and foliage elsewhere remain intact. Preserve
# all source actual geometry in earlier 724 WIP.
changed=[]
for name in ['continuous physical hedge','continuous physical hedge north extension','measured hedge profile full route leaf extension']:
 o=bpy.data.objects.get(name)
 if not o or o.type!='MESH':continue
 me=o.data;V=np.empty(len(me.vertices)*3,'f4');me.vertices.foreach_get('co',V);V=V.reshape(-1,3);M=np.array(o.matrix_world);W=V@M[:3,:3].T+M[:3,3];Z=-W[:,1]
 idx=np.argsort(centers[:,1]);zc=centers[idx,1];j=np.searchsorted(zc,Z);j=np.clip(j,1,len(zc)-1);j0=j-1;sel=np.where(abs(Z-zc[j0])<abs(Z-zc[j]),j0,j);k=idx[sel]
 # Smooth local compression of old high hedge, letting the shaped shrub
 # determine the top at its actual measured elevation.
 dist=abs(Z-centers[k,1]);u=np.clip(1-dist/(rads[k]+.65),0,1);w=u*u*(3-2*u);target=tops[k]-.37
 W[:,2]-=np.maximum(W[:,2]-target,0)*w
 keep=w>.01;new=(W-M[:3,3])@np.linalg.inv(M[:3,:3]).T;me.vertices.foreach_set('co',new.astype('f4').ravel());me.update();changed.append({'object':name,'locallyCompressedVertices':int(keep.sum())})
# Existing physical materials from the earlier hedge leaf geometry.
mats=[bpy.data.materials.get('evergreen waxy analog '+str(i)) for i in range(6)];assert all(mats)
core=bpy.data.materials.new('743 dark organic shrub interior');core.use_nodes=True;n=core.node_tree.nodes;l=core.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.013,.035,.010,1);bs.inputs['Roughness'].default_value=.92
tex=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=45;noise.inputs['Detail'].default_value=3;l.new(tex.outputs['Object'],noise.inputs[0]);r=n.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(.009,.022,.006,1);r.color_ramp.elements[1].color=(.030,.070,.018,1);l.new(noise.outputs['Fac'],r.inputs[0]);l.new(r.outputs[0],bs.inputs['Base Color']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.32;bump.inputs['Distance'].default_value=.025;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal'])
templates=[]
for i in range(3):
 col=bpy.data.collections.new('743 rounded shrub leaf template '+str(i));col.use_fake_user=True
 # Normalized shrub: width2, height2, centered at origin, later scaled to
 # actual measured top/bottom. Inner core is mostly hidden by leaf surface.
 bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=16,radius=.82);o=bpy.context.object;o.name='743 irregular compact shrub core '+str(i)
 for v in o.data.vertices:
  v.co*=float(rng.uniform(.94,1.06))
 o.data.materials.append(core)
 for f in o.data.polygons:f.use_smooth=True
 for c in list(o.users_collection):c.objects.unlink(o)
 col.objects.link(o)
 V=[];F=[];I=[]
 for j in range(2300):
  n0=rng.normal(size=3);n0/=np.linalg.norm(n0);center=n0*float(rng.uniform(.81,.985));theta=rng.uniform(0,2*math.pi);a=np.cross(n0,[0,0,1.] if abs(n0[2])<.90 else [1.,0,0]);a/=np.linalg.norm(a);b=np.cross(n0,a);t=a*math.cos(theta)+b*math.sin(theta);q=-a*math.sin(theta)+b*math.cos(theta)
  length=float(rng.uniform(.07,.115));width=length*float(rng.uniform(.44,.68));curve=float(rng.uniform(.008,.018))
  pts=[center-t*length*.5,center-t*length*.25-q*width*.45,center+t*length*.23-q*width*.5,center+t*length*.5,center+t*length*.23+q*width*.5,center-t*length*.25+q*width*.45,center+n0*curve]
  ix=len(V);V.extend([tuple(v) for v in pts]);
  for k in range(6):F.append((ix+k,ix+(k+1)%6,ix+6));I.append(int(rng.integers(len(mats))))
 me=bpy.data.meshes.new('743 individually curved boxwood leaves '+str(i));me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('743 individual curved leaves '+str(i),me);col.objects.link(o)
 for m in mats:me.materials.append(m)
 for poly,j in zip(me.polygons,I):poly.material_index=j;poly.use_smooth=True
 templates.append(col)
for i,q in enumerate(rows):
 x,z=q['centerXZ'];h=q['heightM'];r=q['radiusM'];top=q['topY'];o=bpy.data.objects.new(f'743 photo-supported rounded shrub {i:02d}',None);o.instance_type='COLLECTION';o.instance_collection=templates[i%3];bpy.context.collection.objects.link(o);o.location=(x,-z,top-h*.5);o.scale=(r*.83,r,h*.5);o.rotation_euler.z=float(rng.uniform(0,2*math.pi))
rep={'measuredSupportShrubCandidates':len(rows),'physicalLeafInstancesPerShrub':2300,'sharedTemplates':3,'approximateTotalVisibleLeafShapes':len(rows)*2300,'oldHedgeLocalizedCompression':changed,'limits':'Existing rectangular hedge lowered locally around actual independently supported vegetation centers. Rounded form/individual leaves inferred, not measured species or survey. Existing hedge elsewhere preserved. Actual heldout render must validate.'};(d/'topiary-743-public.json').write_text(json.dumps(rep,indent=2));print('743',rep,flush=True)
