"""Exact per-visible-mesh topology/coordinates and world transform consistency.
Material/light changes must not change walkable physical geometry.
"""
import bpy,numpy as np,json,hashlib,sys
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-night-heritage-material-1936';tag=sys.argv[-1]
s=bpy.context.scene;cache={};records={}
for ob in s.objects:
 if ob.type!='MESH':continue
 m=ob.data;key=m.name
 if key not in cache:
  h=hashlib.sha256();v=np.empty(len(m.vertices)*3,dtype='<f4');m.vertices.foreach_get('co',v);h.update(v.tobytes())
  l=np.empty(len(m.loops),dtype='<i4');m.loops.foreach_get('vertex_index',l);h.update(l.tobytes());p=np.empty(len(m.polygons),dtype='<i4');m.polygons.foreach_get('loop_total',p);h.update(p.tobytes());cache[key]=h.hexdigest()
 records[ob.name]={'geometry':cache[key],'matrix':hashlib.sha256(np.asarray(ob.matrix_world,dtype='<f4').tobytes()).hexdigest(),'hideRender':ob.hide_render}
(O/f'{tag}-geometry-hashes-private.json').write_text(json.dumps(records,sort_keys=True));print(tag,len(records),len(cache),hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest())
