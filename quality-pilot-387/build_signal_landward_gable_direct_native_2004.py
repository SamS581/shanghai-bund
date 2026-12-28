"""Apply source-correlated direct native panorama colors to existing physical
facade faces. Keep every original mesh, recess, trim, scaffold and original UV;
new local UV and material alpha only in actual corroborated image regions.
Dusk recorded appearance is not measured reflectance; no new geometry."""
import bpy,numpy as np,json,sys,hashlib,os
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];broad=os.environ.get('BUND_GABLE_OBJECT_GATE')=='1';D=json.loads((R/('landward-gable-direct-native-broad-material-map-private.json'if broad else'landward-gable-direct-native-material-map-private.json')).read_text());P=R/('landward-gable-direct-native-broad-textures-private'if broad else'landward-gable-direct-native-textures-private');o=bpy.data.objects['1679 source constrained adjoining gable wing'];m=o.data;V=np.array([tuple(v.co)for v in m.vertices],dtype='<f4');L0=np.array([l.vertex_index for l in m.loops],dtype='<i4');oldUV=[np.array([tuple(v.uv)for v in u.data],dtype='<f4')for u in m.uv_layers];oldName=m.uv_layers.active.name if m.uv_layers.active else None;uv=m.uv_layers.new(name='2004 direct native facade local face UV');nfaces=0
for j,v in D.items():
 p=m.polygons[int(j)];assert len(v['uv'])==len(p.loop_indices);old=m.materials[p.material_index];assert old.use_nodes and any(k in old.name for k in (('warm historic ashlar','gray observed scaffold fabric','limestone trim','dark historic recess')if broad else('warm historic ashlar','gray observed scaffold fabric')));mat=old.copy();mat.name=f'2004 observed direct source face {nfaces}';n=mat.node_tree.nodes;L=mat.node_tree.links;bs=next((a for a in n if a.type=='BSDF_PRINCIPLED'),None);out=next(a for a in n if a.type=='OUTPUT_MATERIAL');assert bs is not None and out.inputs['Surface'].is_linked
 tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(P/v['texture']),check_existing=False);tex.image.pack();tex.extension='CLIP';u=n.new('ShaderNodeUVMap');u.uv_map=uv.name;L.new(u.outputs['UV'],tex.inputs['Vector']);a=n.new('ShaderNodeMath');a.operation='MULTIPLY';a.inputs[1].default_value=(.66 if broad else .82)if mode=='dusk'else .75;L.new(tex.outputs['Alpha'],a.inputs[0])
 if mode=='dusk':
  orig=out.inputs['Surface'].links[0].from_socket;em=n.new('ShaderNodeEmission');L.new(tex.outputs['Color'],em.inputs['Color']);sh=n.new('ShaderNodeMixShader');L.new(a.outputs[0],sh.inputs[0]);L.new(orig,sh.inputs[1]);L.new(em.outputs[0],sh.inputs[2]);L.new(sh.outputs[0],out.inputs['Surface'])
 else:
  mix=n.new('ShaderNodeMixRGB');mix.inputs[1].default_value=bs.inputs['Base Color'].default_value
  if bs.inputs['Base Color'].is_linked:L.new(bs.inputs['Base Color'].links[0].from_socket,mix.inputs[1])
  L.new(a.outputs[0],mix.inputs[0]);L.new(tex.outputs['Color'],mix.inputs[2]);L.new(mix.outputs[0],bs.inputs['Base Color'])
 ix=len(m.materials);m.materials.append(mat);p.material_index=ix
 for k,l in enumerate(p.loop_indices):uv.data[l].uv=v['uv'][k]
 nfaces+=1
if oldName:m.uv_layers.active=m.uv_layers[oldName];m.uv_layers[oldName].active_render=True
assert np.array_equal(V,np.array([tuple(v.co)for v in m.vertices],dtype='<f4'))and np.array_equal(L0,np.array([l.vertex_index for l in m.loops],dtype='<i4'))
for i,a in enumerate(oldUV):assert np.array_equal(a,np.array([tuple(v.uv)for v in m.uv_layers[i].data],dtype='<f4'))
rep={'mode':mode,'texturedExistingFaces':nfaces,'originalMeshFaces':len(m.polygons),'geometryAndOriginalUVExact':True,'geometrySHA256':hashlib.sha256(V.tobytes()+L0.tobytes()).hexdigest(),'limits':'Corroborated direct original photo material, preserve original geometry including trims and recesses. New source mask only, approximate appearance not precise reflectance or physical fine relief.'};print(rep,flush=True);(R/f'landward-gable-direct-native-{"broad-" if broad else ""}build-{mode}-public.json').write_text(json.dumps(rep,indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-landward-gable-direct-native{"-broad" if broad else ""}-2004-trial.blend'),compress=False)
