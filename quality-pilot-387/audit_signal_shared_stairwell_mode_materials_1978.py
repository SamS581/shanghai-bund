"""Confirm original day/night corresponding mesh geometry and materials
before synchronizing selected local physical structure."""
import bpy,json,sys,numpy as np,hashlib
from pathlib import Path
mode=sys.argv[-1];O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';names=['1656 upper path scoped to fitted landward edge','1703 source-bounded stair and connected landing','1742 source-constrained long recessed stair and guard']
result=[]
for name in names:
 o=bpy.data.objects[name];P=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='<f4');idx=np.array([l.vertex_index for l in o.data.loops],dtype='<i4')
 slots=[]
 for i,slot in enumerate(o.material_slots):
  m=slot.material;data={'index':i,'name':m.name if m else None,'nodes':[]}
  if m and m.use_nodes:
   for n in m.node_tree.nodes:
    if n.type=='BSDF_PRINCIPLED':
     data['nodes'].append({'type':n.type,'baseColor':list(n.inputs['Base Color'].default_value),'metallic':n.inputs['Metallic'].default_value,'roughness':n.inputs['Roughness'].default_value,'emissionStrength':n.inputs['Emission Strength'].default_value,'baseColorLinked':n.inputs['Base Color'].is_linked})
    if n.type=='EMISSION':data['nodes'].append({'type':n.type,'color':list(n.inputs['Color'].default_value),'strength':n.inputs['Strength'].default_value,'colorLinked':n.inputs['Color'].is_linked})
    if n.type=='TEX_IMAGE' and n.image:data['nodes'].append({'type':n.type,'name':n.image.name,'packed':bool(n.image.packed_file)})
  slots.append(data)
 result.append({'object':name,'vertexCount':len(P),'loopCount':len(idx),'meshHashSHA256':hashlib.sha256(P.tobytes()+idx.tobytes()).hexdigest(),'slots':slots})
(O/f'stairwell-{mode}-original-mode-material-audit-public.json').write_text(json.dumps({'mode':mode,'objects':result,'limits':'Model mesh data and material node configuration only. No source photo derivatives.'},indent=2));print(mode,[(r['object'],r['meshHashSHA256'],[(q['index'],q['name'])for q in r['slots']]) for r in result],flush=True)
