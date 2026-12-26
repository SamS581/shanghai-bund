"""Actual Blender mesh footprint inventory for preserving existing
higher-detail landmark/context geometry when adding broad city LOD.
No render and no changes to the scene."""
from pathlib import Path
import bpy,json,numpy as np
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/journey-expansion-1493/elevated-city-1506'
prefix=('solid building','solid east context','measured pearlLandmark','measured upperLandmarks','measured eastFacadeLandmarks','Shanghai Tower physical','SWFC physical','Jin Mao physical','Pearl support','873 ','887 ','921 ')
r=[];ground=[]
for o in bpy.data.objects:
 if o.type!='MESH' or not len(o.data.vertices):continue
 if o.name.startswith(prefix):
  a=np.array([o.matrix_world@Vector(x)for x in o.bound_box]);lo=a.min(0);hi=a.max(0)
  if hi[2]-lo[2]<1:continue
  r.append({'name':o.name,'boundsXZ':[float(lo[0]),float(-hi[1]),float(hi[0]),float(-lo[1])],'baseY':float(lo[2]),'topY':float(hi[2]),'visible':not o.hide_render,'vertexCount':len(o.data.vertices),'materialNames':[m.name for m in o.data.materials if m]})
 elif any(x in o.name.lower() for x in ('ground','land','water','river')) and len(ground)<120:
  a=np.array([o.matrix_world@Vector(x)for x in o.bound_box]);lo=a.min(0);hi=a.max(0)
  ground.append({'name':o.name,'boundsXZ':[float(lo[0]),float(-hi[1]),float(hi[0]),float(-lo[1])],'baseY':float(lo[2]),'topY':float(hi[2]),'visible':not o.hide_render})
(p/'existing-city-1508-private.json').write_text(json.dumps({'buildingObjects':r,'terrainObjects':ground},indent=2));print('existing city',len(r),'terrain',len(ground),flush=True)
