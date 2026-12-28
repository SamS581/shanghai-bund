"""Audit actual nearby historic building material and light assignment,
without changing scene. Source angular registration only diagnoses which
facade areas need physically plausible local illumination."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;out=[];private=[]
# Target identified real model behind source warm-region tree occlusion.
for o in s.objects:
 if o.type!='MESH' or not o.name.startswith('1651 Asia and Club licensed reference geometry'):continue
 M=o.matrix_world;P=np.array([M@Vector(v)for v in o.bound_box]);center=P.mean(0);mat=[]
 for i,m in enumerate(o.data.materials):
  if not m:continue
  n=next((a for a in m.node_tree.nodes if a.type=='BSDF_PRINCIPLED'),None) if m.use_nodes else None
  if not n:continue
  def val(k):
   p=n.inputs[k];v=p.default_value;return {'value':list(v) if hasattr(v,'__len__')else float(v),'linked':bool(p.links)}
  mat.append({'name':m.name,'base':val('Base Color'),'emission':val('Emission Color'),'strength':val('Emission Strength'),'roughness':val('Roughness'),'polygons':sum(1 for p in o.data.polygons if p.material_index==i)})
 lights=[]
 for l in s.objects:
  if l.type!='LIGHT' or l.hide_render:continue
  dist=float((l.matrix_world.translation-Vector(center)).length)
  if dist<80:lights.append({'name':l.name,'distanceM':dist,'type':l.data.type,'energyW':float(l.data.energy),'color':list(l.data.color)})
 out.append({'object':o.name,'triangles':len(o.data.polygons),'dimensionsM':np.ptp(P,axis=0).tolist(),'materials':mat,'nearLightCount':len(lights),'nearestLights':sorted(lights,key=lambda x:x['distanceM'])[:10]})
 private.append({'name':o.name,'cornerBoundsXYZ':P.tolist(),'centerXYZ':center.tolist(),'lights':lights})
 print(out[-1],flush=True)
(R/'northern-historic-facade-audit-public.json').write_text(json.dumps({'limits':'Existing physical scene material and lamp inventory, no measured photometry.','objects':out},indent=2));(R/'northern-historic-facade-audit-private.json').write_text(json.dumps(private,indent=2))
