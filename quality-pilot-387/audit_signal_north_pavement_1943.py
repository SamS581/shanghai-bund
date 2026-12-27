"""Inspect physical north upper path materials against selected native granite deck.
No render or geometry changes. Identify inherited generic surfaces blocking quality.
"""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-pavement-audit-1943';O.mkdir(exist_ok=True)
P=J/'signal-reintegrated-context-1941/signal-night-restored-historic-context-1941.blend'
bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(str(P),link=False)as(f,b):
 names=[n for n in f.objects if n in ['1656 upper path scoped to fitted landward edge','1792 connected graded photographic-pattern stone deck']or n.startswith(('1876 ','1792 connected upper'))]
 b.objects=names
rep=[]
for o in b.objects:
 if not o or o.type!='MESH':continue
 bpy.context.scene.collection.objects.link(o);V=np.array([tuple(o.matrix_world@Vector(v))for v in o.bound_box])
 m=[]
 for ma in o.data.materials:
  if not ma or not ma.use_nodes:continue
  n=ma.node_tree.nodes
  m.append({'name':ma.name,'images':[{'name':q.image.name,'packed':bool(q.image.packed_file)}for q in n if q.type=='TEX_IMAGE'and q.image],'nodeNames':[q.name for q in n],'hasUV':len(o.data.uv_layers)>0})
 rep.append({'object':o.name,'faces':len(o.data.polygons),'boundsXYZ':np.stack([V.min(0),V.max(0)]).tolist(),'materials':m})
(O/'north-pavement-materials-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
