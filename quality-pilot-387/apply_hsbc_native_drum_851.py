"""Sharper fixed daylight appearance for true measured octagon, central
pedestal and physical stone upper cornice. Preserve existing 3D cap,
baluster geometry and dusk/night appearance. Test candidate separately."""
import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-native-drum-850'
r=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));C=np.array(r['centerXZ']);ang=np.deg2rad(r['eastNormalAngleDeg']);E=Vector((np.cos(ang),-np.sin(ang),0));N=Vector((np.sin(ang),np.cos(ang),0));O=Vector((C[0],-C[1],0))
def layer(old,name,file,uv=None):
 ma=old.copy();ma.name=name;ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');prev=out.inputs['Surface'].links[0].from_socket
 for q in n:
  if q.type=='VALUE' and q.name=='603 observed day architecture toggle':q.name='851 suppressed old day projector';q.outputs[0].default_value=0
 tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(d/file),check_existing=True);tex.image.pack();tex.extension='CLIP'
 if uv:
  node=n.new('ShaderNodeUVMap');node.uv_map=uv;l.new(node.outputs['UV'],tex.inputs['Vector'])
 else:
  uvnode=n.new('ShaderNodeTexCoord');l.new(uvnode.outputs['UV'],tex.inputs['Vector'])
 mode=n.new('ShaderNodeValue');mode.name='840 native day fixed facade';mode.outputs[0].default_value=0.
 w=n.new('ShaderNodeMath');w.operation='MULTIPLY';l.new(tex.outputs['Alpha'],w.inputs[0]);l.new(mode.outputs[0],w.inputs[1])
 weight=n.new('ShaderNodeMath');weight.operation='MULTIPLY';l.new(w.outputs[0],weight.inputs[0]);weight.inputs[1].default_value=.92
 em=n.new('ShaderNodeEmission');l.new(tex.outputs['Color'],em.inputs[0]);em.inputs['Strength'].default_value=1.
 mix=n.new('ShaderNodeMixShader');l.new(weight.outputs[0],mix.inputs[0]);l.new(prev,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
 return ma
# The 724 selected base retained the older drum rather than the 644 trial.
# Instantiate the measured geometry for THIS candidate without creating a
# large duplicate .blend. The improved native photos now warrant retesting.
if bpy.data.objects.get('landmark 178407325 part 643 measured flat wall face 0') is None:
 src=(p/'apply_hsbc_measured_drum_local_644.py').read_text()
 src=src.split(';bpy.ops.wm.save_as_mainfile(')[0]
 exec(compile(src,'measured 644 geometry, no save','exec'),{'__name__':'__main__'})
rows=[]
for i in [0,6,7]:
 name=f'landmark 178407325 part 643 measured flat wall face {i}';o=bpy.data.objects.get(name)
 assert o and o.type=='MESH',name
 assert len(o.data.materials)>0
 for k,ma in enumerate(list(o.data.materials)):
  if not ma:continue
  o.data.materials[k]=layer(ma,f'851 fixed day drum {i}',f'face-{i}-2025-day.png')
 rows.append({'object':name,'faces':len(o.data.polygons)})
# Lower pedestal front is an existing quad: lock the real window-grid image
# to along/height coordinates, not a camera projection.
o=bpy.data.objects['landmark 178407325 part 5'];me=o.data;M=o.matrix_world
v=[M@q.co for q in me.vertices];ns=np.array([(q-O).dot(N) for q in v]);ys=np.array([q.z for q in v]);uv=me.uv_layers.new(name='851 Lower fixed local UV')
lo,hi=float(ns.min()),float(ns.max());y0,y1=float(ys.min()),float(ys.max())
for f in me.polygons:
 for li in f.loop_indices:
  i=me.loops[li].vertex_index;uv.data[li].uv=((hi-ns[i])/(hi-lo),(ys[i]-y0)/(y1-y0))
for k,ma in enumerate(list(me.materials)):
 if ma:me.materials[k]=layer(ma,'851 fixed day lower pedestal','face-lower-2025-day.png',uv.name)
rows.append({'object':o.name,'faces':len(me.polygons),'boundsAlongY':[lo,hi,y0,y1]})
# Correct high false coping on broad wings according to native full-width
# atlas; source plane upper wall edge was independently observed at 25.1–25.75m
# vs existing 26.6m. Only simple front-facing wing vertex band, no named
# central drum or tall parapet ornaments changed. Add shallow continuous
# stone backing behind the authored parapet so the visible gap cannot
# expose sky. Render before accepting.
band=[]
for i in [0,1]:
 obj=bpy.data.objects[f'landmark 178407325 part {i}'];M=obj.matrix_world;inv=M.inverted();ct=0
 for q in obj.data.vertices:
  v=M@q.co;nn=(v-O).dot(N)
  if abs(nn)>12 and 25.7<v.z<27.0:
   v.z=25.45;q.co=inv@v;ct+=1
 obj.data.update();band.append({'part':i,'clampedWingTopVertices':ct})
# Roof cornice backing: E recessed 0.14m behind the atlas wall .4156.
# The strip is intentionally narrow and at observed parapet elevation.
mat=bpy.data.materials.new('851 weathered limestone coping');mat.diffuse_color=(.31,.27,.21,1);mat.use_nodes=True;bs=mat.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.31,.27,.21,1);bs.inputs['Roughness'].default_value=.82
noise=mat.node_tree.nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=28;noise.inputs['Detail'].default_value=3
tex=mat.node_tree.nodes.new('ShaderNodeTexCoord');mat.node_tree.links.new(tex.outputs['Object'],noise.inputs['Vector']);bump=mat.node_tree.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.18;bump.inputs['Distance'].default_value=.012;mat.node_tree.links.new(noise.outputs['Fac'],bump.inputs['Height']);mat.node_tree.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
def strip(label,n0,n1,e0,e1,z0,z1):
 V=[]
 for z in [z0,z1]:
  for n,e in [(n0,e0),(n1,e0),(n1,e1),(n0,e1)]: V.append(tuple(O+N*n+E*e+Vector((0,0,z))))
 F=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
 me=bpy.data.meshes.new(label);me.from_pydata(V,[],F);me.materials.append(mat);obj=bpy.data.objects.new(label,me);bpy.context.collection.objects.link(obj);obj.pass_index=6002
 bevel=obj.modifiers.new('Weathered eased coping','BEVEL');bevel.width=.025;bevel.segments=2
for i,(a,b) in enumerate([(-41.7,-12.0),(12.0,43.1)]):
 strip(f'landmark 178407325 851 parapet backing {i}',a,b,-.5,.26,24.65,25.40)
 strip(f'landmark 178407325 851 fine coping {i}',a,b,-.5,.48,25.36,25.50)
rep={'rows':rows,'wingRoofGeometry':band,'newCopingStrips':4,'observedParapetYApproxM':25.45,'limits':'Three source-visible fixed drum faces, one pedestal front. Cap, rear faces and old dusk/night material retained. Wing upper wall correction approximate from measured photographic plane silhouette and small stone backing. No result until actual renders.'};(d/'scene-report-public.json').write_text(json.dumps(rep,indent=2));print('851',rep,flush=True)
