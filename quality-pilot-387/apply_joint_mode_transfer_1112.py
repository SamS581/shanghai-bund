"""Physically shaded north-bank material transfer for daylight and night.
Use public day color anchors and high-detail corrected dusk structural maps,
source-bright window pattern only for inferred night emission. Apply to exact
corrected existing mesh polygons; no billboard, no geometry additions. Original
materials and dusk textures preserved. Day/night true render tests required."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016/joint-bank-1091/mode-transfer-1111';r=json.load(open(p/'report-1111-private.json'));groups={}
for q in r['faces']:groups.setdefault(q['object'],[]).append(q)
rows=[];strength=[]
for name,faces in groups.items():
 o=bpy.data.objects[name];o.data=o.data.copy();me=o.data;original=[poly.material_index for poly in me.polygons];new=original.copy();uv=me.uv_layers.new(name='1112 corrected facade metric UV');count=0
 for q in faces:
  fi=q['face'];poly=me.polygons[fi];assert set(int(i) for i in poly.vertices)==set(q['vertexIndices']),(name,fi);old=me.materials[original[fi]];mc=old.copy();mc.name=f"1112 physical mode {q['objectId']}:{fi}";n=mc.node_tree.nodes;l=mc.node_tree.links;bs=next((node for node in n if node.type=='BSDF_PRINCIPLED'),None)
  if not bs:continue
  # UV correspondence via exact corrected world-space vertex tuple from bake;
  # original mesh coordinates can be used before 1109 mode hook switches.
  G=json.load(open(p.parent/'geometry-1091-private.json'));G0=json.load(open(p.parent.parent/'actual-north-context-1029-private.json'));VV=np.asarray(G.get(str(q['objectId']),G0[q['objectId']])['V']);P=np.asarray(q['cornersWorld']);uvs=[(0,0),(1,0),(1,1),(0,1)]
  for li in poly.loop_indices:
   vi=me.loops[li].vertex_index;j=int(np.argmin(np.linalg.norm(P-VV[vi],axis=1)));uv.data[li].uv=uvs[j]
  tex=n.new('ShaderNodeTexImage');tex.name='1112 inferred public-day diffuse';tex.image=bpy.data.images.load(str(p/q['dayAlbedo']),check_existing=True);tex.extension='CLIP';t=n.new('ShaderNodeUVMap');t.uv_map=uv.name;l.new(t.outputs[0],tex.inputs[0]);mix=n.new('ShaderNodeMixRGB');l.new(tex.outputs['Alpha'],mix.inputs[0]);base=bs.inputs['Base Color'];oldlink=base.links[0].from_socket if base.is_linked else None
  if oldlink:l.new(oldlink,mix.inputs[1])
  else:mix.inputs[1].default_value=base.default_value
  l.new(tex.outputs['Color'],mix.inputs[2]);l.new(mix.outputs[0],base)
  E=n.new('ShaderNodeTexImage');E.name='1112 source-dusk inferred night occupancy';E.image=bpy.data.images.load(str(p/q['nightEmission']),check_existing=True);E.extension='CLIP';l.new(t.outputs[0],E.inputs[0]);v=n.new('ShaderNodeValue');v.name='1112 inferred night activation';v.outputs[0].default_value=0.;strength.append(v);a=n.new('ShaderNodeMath');a.operation='MULTIPLY';l.new(v.outputs[0],a.inputs[0]);l.new(E.outputs['Alpha'],a.inputs[1]);m=n.new('ShaderNodeMath');m.operation='MAXIMUM';l.new(a.outputs[0],m.inputs[1]);em=bs.inputs['Emission Strength'];oldem=em.links[0].from_socket if em.is_linked else None
  if oldem:l.new(oldem,m.inputs[0])
  else:m.inputs[0].default_value=em.default_value
  l.new(m.outputs[0],em);ec=bs.inputs['Emission Color'];emix=n.new('ShaderNodeMixRGB');l.new(a.outputs[0],emix.inputs[0]);oldec=ec.links[0].from_socket if ec.is_linked else None
  if oldec:l.new(oldec,emix.inputs[1])
  else:emix.inputs[1].default_value=ec.default_value
  l.new(E.outputs['Color'],emix.inputs[2]);l.new(emix.outputs[0],ec)
  mi=len(me.materials);me.materials.append(mc);new[fi]=mi;count+=1
 if count:rows.append((o,original,new,count))
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);enabled=mode in ('day','night')
 for o,old,new,_ in rows:o.data.polygons.foreach_set('material_index',new if enabled else old);o.data.update()
 for v in strength:v.outputs[0].default_value=1.75 if mode=='night' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1112-public.json').write_text(json.dumps({'objects':len(rows),'faces':sum(x[-1] for x in rows),'dayDiffuseTransfer':True,'nightInferredWindowEmission':True,'mode':'day/night only','limits':'Inferred physical material from source detail and palette, old direct public day source projector remains. Night emission positions from dusk bright source regions, actual nocturnal light state unmeasured. Actual comparison required.'},indent=2));print('1112 material transfer',len(rows),sum(x[-1] for x in rows),flush=True)
