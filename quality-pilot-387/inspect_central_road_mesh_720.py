"""Extract exact existing mapped road cross-sections and available vehicle
instance templates before extending the street context."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'central-road-715'
o=bpy.data.objects['mapped road west/east carriageways'];rows=[]
for f in o.data.polygons:
 V=np.array([o.matrix_world@o.data.vertices[i].co for i in f.vertices]);X=V[:,0];Y=V[:,2];Z=-V[:,1]
 if Z.max()<-55 or Z.min()>160:continue
 rows.append({'vertsWorldM':np.stack([X,Y,Z],-1).tolist(),'material':o.data.materials[f.material_index].name if len(o.data.materials) else None})
inst=[]
for o in bpy.data.objects:
 if o.instance_type=='COLLECTION' and o.instance_collection and any(s in (o.name+' '+o.instance_collection.name).lower() for s in ('car','vehicle','bus','sedan','taxi')):
  inst.append({'name':o.name,'collection':o.instance_collection.name,'worldM':[o.location.x,o.location.z,-o.location.y],'rotation':list(o.rotation_euler),'scale':list(o.scale),'hidden':o.hide_render})
(d/'existing-road-720-private.json').write_text(json.dumps({'roadFaces':rows,'vehicleInstances':inst},indent=2));print('720',len(rows),'road faces',len(inst),'vehicle instances',flush=True)
