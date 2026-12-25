"""Check day/night round trip restores same physical scene settings in memory.
This is a state test; render comparison is separate."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_benchmark.py').read_text();exec(compile(src.split('scene.render.use_persistent_data=True')[0],'actual_mode_roundtrip','exec'))
def state():
 D={}
 for mat in bpy.data.materials:
  if not mat.name.startswith('landmark ') or not mat.use_nodes:continue
  n=mat.node_tree.nodes;bs=n.get('Principled BSDF');tex=next((q for q in n if q.type=='TEX_IMAGE' and q.image),None)
  if bs is None:continue
  D[mat.name]={'image':tex.image.name if tex else None,'emissionColor':list(bs.inputs['Emission Color'].default_value),'emissionStrength':float(bs.inputs['Emission Strength'].default_value),'emissionLinks':[(l.from_node.name,l.from_socket.name) for l in bs.inputs['Emission Color'].links]}
 return D
lighting('dusk');a=state();lighting('night');b=state();lighting('dusk');c=state();lighting('day');d=state();lighting('dusk');e=state()
changed=sum(a[k]!=b[k] for k in a);bad=[k for k in a if a[k]!=c[k] or a[k]!=e[k]]
rep={'materials':len(a),'nightChangedMaterials':changed,'roundTripMismatches':bad,'passed':not bad and changed>0,'limits':'Actual Blender mesh material state check; does not assert pixel-identical renders.'};(p/'mode-roundtrip-605-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);assert rep['passed']
