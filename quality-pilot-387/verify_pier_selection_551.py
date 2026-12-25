"""Verify selected physical two-face assignment and mode gate in saved scene."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';exec(compile((p/'mode_physical_switch_504.py').read_text(),'modes','exec'));f=json.load(open(p/'pier-surface-faces-543-private.json'))
rows=[]
for idx in [44,56]:
 a=f[idx];o=bpy.data.objects[a['object']];ma=o.data.materials[o.data.polygons[a['face']].material_index];assert ma.name=='546 observed pier face '+str(idx)
 n=ma.node_tree.nodes;g=n['551 dusk-only observed pier blend'];assert g.inputs[0].links[0].from_node.type=='TEX_IMAGE';mix=g.outputs[0].links[0].to_node;bs=next(x for x in n if x.type=='BSDF_PRINCIPLED');assert bs.inputs['Base Color'].links[0].from_node==mix
 states={}
 for mode in ['day','dusk','night']:
  apply_optional_mode(mode);states[mode]=g.inputs[1].default_value
 assert states=={'day':0.,'dusk':1.,'night':0.};rows.append({'faceIndex':idx,'modeGate':states,'packedTexture':bool(g.inputs[0].links[0].from_node.image.packed_file)})
assert all(x['packedTexture'] for x in rows)
(p/'pier-selection-551-report.json').write_text(json.dumps({'selectedFaces':rows,'limits':'Two fixed faces only, verified mode shader gate. Independent dusk render tests performed before gate selection. No day/night realism claim.'},indent=2));print(rows)
