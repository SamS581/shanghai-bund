"""Geographic inventory of actual current upper-path and vegetation objects.
Read-only compact library subset. Locate measured existing canopy before adding new leaves.
"""
import bpy,numpy as np,json,re
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-vegetation-1946';O.mkdir(exist_ok=True);P=J/'signal-reintegrated-context-1941/signal-dusk-restored-historic-context-1941.blend'
bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(str(P),link=False)as(f,b):
 names=[n for n in f.objects if n=='1656 upper path scoped to fitted landward edge' or any(x in n.lower()for x in ['canopy','foliage',' tree ',' shrub','roadside','leaf spray','planting','hedge','leaf crown'])];b.objects=names
A=np.array([185,500]);t=np.array([.570771,.821109]);n=np.array([-.821109,.570771])
def local(v):
 p=np.array([v.x,-v.y])-A;return [float(p@t),float(p@n),float(v.z)]
out={'objects':[],'upperPathSections':[]}
for o in b.objects:
 if not o or o.type!='MESH' or o.hide_render:continue
 bpy.context.scene.collection.objects.link(o);V=np.array([local(o.matrix_world@Vector(v))for v in o.bound_box])
 if o.name=='1656 upper path scoped to fitted landward edge':
  V=np.array([local(o.matrix_world@v.co)for v in o.data.vertices]);P=np.asarray([V[list(p.vertices)].mean(0) for p in o.data.polygons])
  for q in range(-45,46,5):
   select=V[abs(V[:,0]-q)<2.5];at=P[abs(P[:,0]-q)<2.5]
   if len(select)>3:out['upperPathSections'].append({'southQ':q,'acrossMinMax':np.percentile(select[:,1],[0,100]).tolist(),'surfaceYMedian':float(np.median(at[:,2]))if len(at)else float(np.median(select[:,2]))})
  continue
 if V[:,0].max()<-60 or V[:,0].min()>60 or V[:,1].max()<1 or V[:,1].min()>45:continue
 out['objects'].append({'name':o.name,'faces':len(o.data.polygons),'qAcrossYBounds':[V.min(0).tolist(),V.max(0).tolist()]})
(O/'north-vegetation-inventory-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
