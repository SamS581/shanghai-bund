"""Audit actual existing anonymous visitor collection geometry against current physical deck.
No identity inference or user capture reconstruction. World-space bounds include collection offsets and root transforms."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-existing-visitor-support-1861';O.mkdir(exist_ok=True)
s=bpy.context.scene;bpy.context.view_layer.update()
def w(q):return Vector((q[0],-q[2],q[1]))
def xyz(q):return [float(q[0]),float(q[2]),float(-q[1])]
def allBounds(col):
 return [ob.matrix_world@Vector(v)-col.instance_offset for ob in col.all_objects if ob.type=='MESH' and not ob.hide_render for v in ob.bound_box]
def ground(o,x,z):
 inv=o.matrix_world.inverted();ok,p,n,ix=o.ray_cast(inv@w([x,9,z]),inv.to_3x3()@Vector((0,0,-1)),distance=30.)
 return float((o.matrix_world@p).z)if ok else None
terms=('deck','pavement','walkway','sidewalk','terrace','stone apron','plaza','pedestrian floor','steps','stair','road surface','asphalt','seating','street surface','ground')
surfaces=[o for o in s.objects if o.type=='MESH' and not o.hide_render and any(t in o.name.lower()for t in terms)]
deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck']
rep=[]
for ob in s.objects:
 if ob.instance_type!='COLLECTION' or not ob.instance_collection or not any(t in ob.name.lower()for t in ('visitor','standing','pedestrian','seated')) or ob.hide_render:continue
 col=ob.instance_collection;vs=allBounds(col)
 if not vs:continue
 vv=np.asarray([tuple(ob.matrix_world@v)for v in vs]);vmin=vv.min(0);vmax=vv.max(0);center=ob.matrix_world.translation;x,z=float(center.x),float(-center.y);g=ground(deck,x,z)
 hits=[]
 for surf in surfaces:
  p=ground(surf,x,z)
  if p is not None:hits.append([surf.name,p])
 err=None if g is None else float(vmin[2]-g)
 rep.append({'name':ob.name,'asset':col.name,'rootXYZ':xyz(center),'lowestWorldY':float(vmin[2]),'height':float(vmax[2]-vmin[2]),'deckY':g,'deckFootGapM':err,'supportHits':hits,'standing':not 'seated' in ob.name.lower()})
(O/'visitor-support-public.json').write_text(json.dumps({'limits':'Collection world bounds, not anatomical foot positions; only deck intersects will be eligible correction. Surfaces are generated models, not survey.','surfaces':[x.name for x in surfaces],'rows':rep},indent=2))
print('roots',len(rep),'deck',sum(q['deckY']is not None for q in rep),'deck unacceptable',sum(q['deckY']is not None and abs(q['deckFootGapM'])>.045 for q in rep))
for q in rep:
 if q['deckY']is not None and abs(q['deckFootGapM'])>.045:print(q['name'],q['rootXYZ'],q['deckFootGapM'],q['height'])
