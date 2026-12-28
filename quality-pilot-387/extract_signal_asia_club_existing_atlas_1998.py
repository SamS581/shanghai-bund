"""Copy packed source-related material texture bytes into private trial
workspace for a reversible, source-consensus material comparison."""
from pathlib import Path
import bpy,json
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';a=json.loads((R/'asia-club-training-camera-private.json').read_text());out={}
for g,d in a.items():
 m=bpy.data.materials[d['material']];node=next(n for n in m.node_tree.nodes if n.type=='TEX_IMAGE' and n.image);im=node.image;assert im.packed_file is not None
 p=R/f'asia-club-wall{g}-prior-atlas-private.png';p.write_bytes(bytes(im.packed_file.data));out[g]={'material':m.name,'image':im.name,'size':list(im.size),'bytes':p.stat().st_size}
print(out,flush=True)
