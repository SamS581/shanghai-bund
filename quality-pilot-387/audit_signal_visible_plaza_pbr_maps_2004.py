"""Audit actual visible lower plaza physical material image maps and UV
transforms. Determine which atlas or repeat maps are really active."""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';names=('1990 lower plaza calibrated observed surface','1992 source-informed lower plaza curb extension','1656 continuous graded mapped terrain')
res={}
for name in names:
 o=bpy.data.objects.get(name)
 if not o:continue
 m=o.data;rows=[]
 for idx,mat in enumerate(m.materials):
  if not mat or not mat.use_nodes:continue
  if name.startswith('1656') and not any(k in mat.name.lower()for k in ('plaza','stone','curb','carriageway')):continue
  info={'material':mat.name,'faceCount':sum(p.material_index==idx for p in m.polygons),'images':[]}
  for n in mat.node_tree.nodes:
   if n.type=='TEX_IMAGE'and n.image:
    im=n.image;src=[{'nodeName':l.from_node.name,'type':l.from_node.type,'uvMap':getattr(l.from_node,'uv_map',None),'socket':l.from_socket.name}for l in n.inputs['Vector'].links]
    row={'nodeName':n.name,'imageName':im.name,'size':list(im.size),'colorSpace':im.colorspace_settings.name,'packed':bool(im.packed_file),'extension':n.extension,'interpolation':n.interpolation,'vectorInput':src,'downstream':[l.to_node.name for out in n.outputs for l in out.links]};info['images'].append(row)
   if 'mix' in n.name.lower() and n.type=='MATH':info.setdefault('mixAmounts',[]).append({'name':n.name,'operation':n.operation,'constants':[float(v.default_value)for v in n.inputs if not v.is_linked and hasattr(v,'default_value')]})
  if info['images']:rows.append(info)
 res[name]={'meshFaces':len(m.polygons),'uvMaps':[x.name for x in m.uv_layers],'actualMaterials':rows}
print(json.dumps(res,indent=2),flush=True);(R/'visible-plaza-pbr-maps-private.json').write_text(json.dumps(res,indent=2))
