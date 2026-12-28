"""Read actual lower-plaza source texture graph, original named UV maps and
per-face spans. Identify native detail lost to scene texture cap."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';names=('1637 continuous paving bands candidate','1658 unchanged measured local grade, joined material classes','1703 source-bounded stair and connected landing')
res={}
for name in names:
 o=bpy.data.objects.get(name)
 if o is None:continue
 m=o.data;rows=[]
 for idx,mat in enumerate(m.materials):
  if not mat or not mat.use_nodes:continue
  nodes=[n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE' and n.image and 'plaza-observed-reused-old' in n.image.name]
  if not nodes:continue
  n=nodes[0];links=list(n.inputs['Vector'].links);assert len(links)==1;src=links[0].from_node;uvname=getattr(src,'uv_map','') or m.uv_layers.active.name;found=uvname in m.uv_layers;actual=uvname if found else (m.uv_layers.active.name if m.uv_layers.active else None);print('UV reference',name,mat.name,uvname,'found',found,'active',actual,'layers',[x.name for x in m.uv_layers],flush=True)
  if not found:
   rows.append({'sourceImage':n.image.name,'imageSize':list(n.image.size),'requestedUVMap':uvname,'missingNamedUV':True,'activeUVLayer':actual,'actualLayers':[x.name for x in m.uv_layers]});continue
  u=m.uv_layers[uvname];pix=np.array([tuple(x.uv) for x in u.data])*np.array(n.image.size[:]);ranges=[]
  for p in m.polygons:
   if p.material_index!=idx:continue
   q=pix[list(p.loop_indices)];ranges.append([*q.min(0),*q.max(0)])
  if ranges:
   a=np.array(ranges);rows.append({'sourceImage':n.image.name,'imageSize':list(n.image.size),'uvMap':uvname,'uvSource':src.type,'faces':len(a),'facePixelSpanQuantiles':np.quantile(a[:,2:]-a[:,:2],[0,.5,.95,1],axis=0).tolist(),'rangeMin':a[:,:2].min(0).tolist(),'rangeMax':a[:,2:].max(0).tolist()})
 res[name]={'vertices':len(m.vertices),'faces':len(m.polygons),'originalUVLayers':[x.name for x in m.uv_layers],'materials':rows}
print(json.dumps(res,indent=2),flush=True);(R/'lower-plaza-native-tiles-audit-private.json').write_text(json.dumps(res,indent=2))
