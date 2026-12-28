"""Inspect actual existing source-atlas material geometry, UVs and image
dimensions before any photographic material replacement. No mutation."""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';o=bpy.context.scene.objects['1651 Asia and Club licensed reference geometry'];mesh=o.data;UV=mesh.uv_layers.active;assert UV;out={};priv={}
for p in mesh.polygons:
 m=mesh.materials[p.material_index]
 if m is None or 'observed dusk atlas' not in m.name:continue
 name=m.name;entry=out.setdefault(name,{'faceCount':0,'images':[]});entry['faceCount']+=1
 if not entry['images'] and m.use_nodes:
  for n in m.node_tree.nodes:
   if n.type=='TEX_IMAGE' and n.image:entry['images'].append({'node':n.name,'imageName':n.image.name,'dimensions':list(n.image.size),'colorSpace':n.image.colorspace_settings.name})
 P=[list(o.matrix_world@mesh.vertices[mesh.loops[j].vertex_index].co)for j in p.loop_indices];uv=[list(UV.data[j].uv)for j in p.loop_indices]
 priv.setdefault(name,[]).append({'verticesXYZ':P,'uv':uv,'face':p.index})
print(out,flush=True);(R/'asia-club-atlas-audit-public.json').write_text(json.dumps({'limits':'Existing modeled UV and image inventory. No source image contents or exact local UV/world coordinates published.','materials':out},indent=2));(R/'asia-club-atlas-audit-private.json').write_text(json.dumps(priv))
