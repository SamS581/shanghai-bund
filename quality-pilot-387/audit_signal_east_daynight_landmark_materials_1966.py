"""Inspect mode-specific packed photo projector and physical material candidates
before transferring selected dusk landmark geometry. No scene edit."""
import bpy,json,sys
from pathlib import Path
mode=sys.argv[-1];J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958'
out={'mode':mode,'objects':{},'modeEastMaterials':[]}
for name in ['solid east context 164970992','solid east context 448242492','measured eastFacadeLandmarks','measured upperLandmarks','measured pearlLandmark']:
 o=bpy.data.objects.get(name)
 if not o:continue
 entries=[]
 for m in o.data.materials:
  if m is None:continue
  row={'name':m.name,'nodes':[],'images':[],'groups':[]}
  if m.use_nodes:
   for n in m.node_tree.nodes:
    if n.type=='GROUP' and n.node_tree:
     row['groups'].append({'name':n.node_tree.name,'outputs':[q.name for q in n.outputs]})
    if n.type=='TEX_IMAGE' and n.image:
     row['images'].append({'name':n.image.name,'packed':bool(n.image.packed_file),'size':list(n.image.size)})
    if n.type=='BSDF_PRINCIPLED':
     row['principled']={q.name:(list(q.default_value) if hasattr(q.default_value,'__len__') else q.default_value) for q in n.inputs if q.name in ['Base Color','Metallic','Roughness','Emission Color','Emission Strength'] and not q.is_linked}
    if n.type=='OUTPUT_MATERIAL':row['outputSource']=[k.from_node.name for k in n.inputs['Surface'].links]
  entries.append(row)
 out['objects'][name]={'materialSlots':entries,'bounds':[list(o.matrix_world@__import__('mathutils').Vector(c))for c in o.bound_box]}
for m in bpy.data.materials:
 if m.use_nodes and ('east' in m.name.lower()) and (mode in m.name.lower() or 'measured' in m.name.lower()):
  out['modeEastMaterials'].append(m.name)
(O/f'east-{mode}-landmark-material-audit-public.json').write_text(json.dumps(out,indent=2));print({k:[q['name']for q in v['materialSlots']]for k,v in out['objects'].items()})
