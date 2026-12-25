"""Reconstruct a solid, photo-constrained stone seating ledge with
rounded shrubs behind it. Inferred width/slab joints and botanical forms
remain explicit. The old flat hedge is lowered only within the fitted band.
Use direct dusk radiance only in corroborated texels."""
import bpy,numpy as np,json,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'central-garden-747';D=np.load(d/'seat-profile-748-private.npz');pr=D['profile'];width=float(D['width']);z0,z1=pr[[0,-1],0];R=json.load(open(d/'row-750-private.json'));rows=R['rows']
# Reuse physical leaf template construction, independently fitting the
# new centers behind the coping. Disable old compression; low groundcover
# is handled explicitly below. Smaller physical leaves produce finer detail.
src=(p/'apply_central_topiary_743.py').read_text();src=src.replace("D=json.load(open(d/'topiary-740-private.json'));rows=D['rows']","D=json.load(open(p/'central-garden-747/row-750-private.json'));rows=D['rows']").replace("for name in ['continuous physical hedge','continuous physical hedge north extension','measured hedge profile full route leaf extension']:","for name in []:").replace('2300','4300').replace('(.07,.115)','(.044,.077)').replace('(.008,.018)','(.005,.012)').replace("d/'topiary-743-public.json'","p/'central-garden-747/row-751-templates-public.json'")
exec(compile(src,'garden_751_plant_templates','exec'))
# shared template code has local globals; reset the authoritative seat paths/dimensions.
d=p/'central-garden-747';D=np.load(d/'seat-profile-748-private.npz');pr=D['profile'];width=float(D['width']);z0,z1=pr[[0,-1],0]
# Reduce the old hedge to low planted soil/groundcover behind stone.
changed=[]
for name in ['continuous physical hedge','continuous physical hedge north extension','measured hedge profile full route leaf extension']:
 o=bpy.data.objects.get(name)
 if not o or o.type!='MESH':continue
 me=o.data;V=np.empty(len(me.vertices)*3,'f4');me.vertices.foreach_get('co',V);V=V.reshape(-1,3);M=np.array(o.matrix_world);W=V@M[:3,:3].T+M[:3,3];z=-W[:,1];w=np.clip((z-z0)/1.2,0,1)*np.clip((z1-z)/1.2,0,1);w=w*w*(3-2*w);front=np.interp(z,pr[:,0],pr[:,1]);g=np.interp(z,pr[:,0],pr[:,2]);W[:,0]-=np.maximum(W[:,0]-(front-width-.07),0)*w;W[:,2]-=np.maximum(W[:,2]-(g+.29),0)*w
 new=(W-M[:3,3])@np.linalg.inv(M[:3,:3]).T;me.vertices.foreach_set('co',new.astype('f4').ravel());me.update();changed.append({'object':name,'modifiedVertices':int((w>.01).sum())})
hidden=0
for o in bpy.data.objects:
 if o.name.startswith('hedge live leaves') and o.type=='EMPTY':
  z=-o.location.y
  if z0+1.2<z<z1-1.2:
   o.hide_render=True;hidden+=1
# Physical stone, micro-material plus corroborated native radiance.
mat=bpy.data.materials.new('751 photo-supported stone seat');mat.use_nodes=True;n=mat.node_tree.nodes;l=mat.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');bs.inputs['Roughness'].default_value=.82
tc=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=90;noise.inputs['Detail'].default_value=3.;l.new(tc.outputs['Object'],noise.inputs['Vector']);r=n.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(.105,.100,.105,1);r.color_ramp.elements[1].color=(.23,.220,.225,1);l.new(noise.outputs['Fac'],r.inputs[0]);l.new(r.outputs['Color'],bs.inputs['Base Color']);b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=.25;b.inputs['Distance'].default_value=.008;l.new(noise.outputs['Fac'],b.inputs['Height']);l.new(b.outputs[0],bs.inputs['Normal'])
im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(d/'seat-native-atlas-749.png'));im.image.pack();im.interpolation='Linear';im.extension='CLIP';uv=n.new('ShaderNodeUVMap');uv.uv_map='actual seat native UV';l.new(uv.outputs['UV'],im.inputs[0]);em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs['Color']);em.inputs['Strength'].default_value=1.
sw=n.new('ShaderNodeValue');sw.name='751 observed seat dusk';sw.outputs[0].default_value=0.;m=n.new('ShaderNodeMath');m.operation='MULTIPLY';l.new(sw.outputs[0],m.inputs[0]);l.new(im.outputs['Alpha'],m.inputs[1]);q=n.new('ShaderNodeMixShader');l.new(m.outputs[0],q.inputs[0]);l.new(bs.outputs[0],q.inputs[1]);l.new(em.outputs[0],q.inputs[2]);l.new(q.outputs[0],out.inputs['Surface'])
base=mat.copy();base.name='751 inferred unobserved stone side';sw2=base.node_tree.nodes.get('751 observed seat dusk');sw2.name='751 fixed unobserved';sw2.outputs[0].default_value=0.
# continuous robust shared mesh; width .55, top bevel 0.025m;
# repeated thin separations every ~1.2m are inferred stone construction.
V=[];F=[];UV=[];I=[]
def quad(a,b,c,e,tex,idx=0):
 i=len(V);V.extend([a,b,c,e]);F.append((i,i+3,i+2,i+1));UV.append([tex[k] for k in (0,3,2,1)]);I.append(idx)
def xyz(z):
 x=np.interp(z,pr[:,0],pr[:,1]);g=np.interp(z,pr[:,0],pr[:,2]);h=np.interp(z,pr[:,0],pr[:,3]);return x,g,h
Z=np.unique(np.r_[np.arange(z0,z1,.25),z1])
for i,(a,b0) in enumerate(zip(Z[:-1],Z[1:])):
 x,g,h=xyz(a);X,G,H=xyz(b0);u0=(a-z0)/(z1-z0);u1=(b0-z0)/(z1-z0);w=width
 # Blender coordinates x,-z,y; UV height 0-.5 front, .5-1 top.
 quad((x,-a,g),(X,-b0,G),(X,-b0,G+H-.025),(x,-a,g+h-.025),[(u0,0),(u1,0),(u1,.48),(u0,.48)])
 quad((x,-a,g+h-.025),(X,-b0,G+H-.025),(X-.025,-b0,G+H),(x-.025,-a,g+h),[(u0,.48),(u1,.48),(u1,.5),(u0,.5)])
 quad((x-.025,-a,g+h),(X-.025,-b0,G+H),(X-w,-b0,G+H),(x-w,-a,g+h),[(u0,.5),(u1,.5),(u1,1),(u0,1)])
 quad((x-w,-a,g+h),(X-w,-b0,G+H),(X-w,-b0,G-.02),(x-w,-a,g-.02),[(0,0)]*4,1)
for z in [z0,z1]:
 x,g,h=xyz(z);quad((x,-z,g),(x,-z,g+h),(x-width,-z,g+h),(x-width,-z,g),[(0,0)]*4,1)
me=bpy.data.meshes.new('751 fitted continuous stone seat mesh');me.from_pydata(V,[],F);me.update();obj=bpy.data.objects.new('751 fitted stone seating edge',me);bpy.context.collection.objects.link(obj);me.materials.append(mat);me.materials.append(base);U=me.uv_layers.new(name='actual seat native UV')
for p0,tex,i in zip(me.polygons,UV,I):
 p0.material_index=i
 for li,a in zip(p0.loop_indices,tex):U.data[li].uv=a
# Narrow shadow seams only (no deep open gaps). Material analogue.
joint=bpy.data.materials.new('751 subtle stone coping expansion joints');joint.diffuse_color=(.07,.065,.07,1);jV=[];jF=[]
for z in np.arange(z0+1.2,z1,1.2):
 x,g,h=xyz(z);dz=.004;i=len(jV);jV.extend([(x+.001,-z+dz,g+.015),(x+.001,-z-dz,g+.015),(x+.001,-z-dz,g+h-.025),(x+.001,-z+dz,g+h-.025),(x-.028,-z+dz,g+h+.001),(x-.028,-z-dz,g+h+.001),(x-width,-z-dz,g+h+.001),(x-width,-z+dz,g+h+.001)]);jF.extend([(i,i+1,i+2,i+3),(i+4,i+5,i+6,i+7)])
jm=bpy.data.meshes.new('751 narrow stone joints');jm.from_pydata(jV,[],jF);jm.update();jo=bpy.data.objects.new('751 stone joints analogue',jm);bpy.context.collection.objects.link(jo);jm.materials.append(joint)
rep={'seatLengthM':float(z1-z0),'solidFaces':len(F),'supportedNativeTexels':json.load(open(d/'seat-bake-749-public.json'))['supportedPixels'],'shrubInstances':len(rows),'leafShapesPerShrub':4300,'localizedOldHedgeChanges':changed,'oldLeafInstancesHidden':hidden,'minimumRearCopingClearanceM':float(min(q['rearCopingClearanceM'] for q in rows)),'limits':'Solid calibrated seat profile, inferred width and stone joint interval; observed dusk radiance on corroborated pixels only, physically shaded unobserved material. Shrub arrangement is based on observed density and height, inferred leaf and species structure. Need independent actual render.'};(d/'scene-751-public.json').write_text(json.dumps(rep,indent=2));print('751',rep,flush=True)
