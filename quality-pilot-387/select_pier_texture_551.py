"""Select only the two independently tested and visually acceptable faces;
retain original stone for all uncovered regions and for day/night.
Run on previously selected 535 scene. No private photos in repository.
"""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'render_pier_texture_546.py').read_text()
# Reuse material creation exactly, without its scene/mode changes or camera render.
part=src[src.index('mats=[]'):src.index('s.render.use_persistent_data=True')]
f=json.load(open(p/'pier-surface-faces-543-private.json'));sel=[44,56]
exec(compile(part,'same_tested_materials','exec'))
for poly,orig,new in mats:poly.material_index=new
for ma in bpy.data.materials:
 if not ma.name.startswith('546 observed pier face '):continue
 n=ma.node_tree.nodes;l=ma.node_tree.links
 # Replace only the factor of the newly created mix, preserving alpha at dusk.
 mix=n['546 observed albedo blend']
 old=mix.inputs[0].links[0].from_socket;gate=n.new('ShaderNodeMath');gate.name='551 dusk-only observed pier blend';gate.operation='MULTIPLY';gate.inputs[1].default_value=1.;l.new(old,gate.inputs[0]);l.new(gate.outputs[0],mix.inputs[0])
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-551-piers-selected.blend'))
print('selected tested dusk face materials',len(mats),flush=True)
