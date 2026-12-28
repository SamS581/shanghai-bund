"""Inspect actual visible building wall surfaces before adding any scenic
architectural illumination. No camera or light change."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene
o=s.objects['1651 Asia and Club licensed reference geometry'];W=o.matrix_world
D=json.loads((R/'nearby-night-optic-fit-0-private.json').read_text());eye=Vector(D['cameraXYZ'])
rows=[]
# Atlas wall faces correspond to source-related exterior planes.
for i,p in enumerate(o.data.polygons):
 m=o.data.materials[p.material_index]
 if m is None or 'observed dusk atlas' not in m.name:continue
 V=np.array([W@o.data.vertices[j].co for j in p.vertices]);n=(W.to_3x3().inverted().transposed()@p.normal).normalized();c=np.mean(V,axis=0)
 if (eye-Vector(c)).dot(n)<0:n=-n
 rows.append({'material':m.name,'verticesXYZ':V.tolist(),'centerXYZ':c.tolist(),'outwardToCamera':list(n),'areaM2':float(p.area),'visibleFacing':float((eye-Vector(c)).normalized().dot(n)),'verticalSpanM':float(np.ptp(V[:,2]))})
 print(m.name,'face',i,'span',np.ptp(V,axis=0),'facing',rows[-1]['visibleFacing'],'normal',list(n),flush=True)
(R/'asia-club-wall-planes-private.json').write_text(json.dumps(rows,indent=2))
(R/'asia-club-wall-planes-public.json').write_text(json.dumps({'limits':'Actual modeled observed-dusk atlas faces; approximate architecture, not surveyed facade lights.','faces':[{k:v for k,v in r.items()if k not in ['verticesXYZ','centerXYZ','outwardToCamera']}for r in rows]},indent=2))
