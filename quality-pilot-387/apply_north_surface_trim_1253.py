"""Rebuild native-sky-trimmed object in fixed world coordinates.
Retain original per-face material and interpolate every UV layer from its
closest source polygon. Dusk-only experiment; preserve day/night meshes."""
import bpy,json,os
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc
p=Path.cwd()/'quality-pilot-387/north-context-1016/white-panels-1199'
q=json.load(open(p/'native-surface-trim-1239-private.json'))['101']
o=bpy.data.objects[q['object']];prev=bpy.app.driver_namespace['apply_selected_923'];prev('dusk');bpy.context.view_layer.update();old=o.data;mat=o.matrix_world.inverted()
V=[mat@Vector((a[0],-a[2],a[1])) for a in q['V']]
oldv=[v.co.copy() for v in old.vertices];oldf=[tuple(f.vertices) for f in old.polygons]
tree=BVHTree.FromPolygons(oldv,oldf)
# Source audit was exported with the dusk hook applied. A concave
# original roof n-gon can be fan-triangulated outside its true boundary
# by the offline rasterizer. Never allow those triangles into the renderer.
# Require all three vertices plus center to lie within 10cm of the actual
# physical surface, then preserve original UV via nearest actual polygon.
def distance(v):
 q=tree.find_nearest(v);return float(q[3]) if q[0] is not None else 1e9
faces=[];rejected=[]
for f in q['F']:
 pts=[V[i] for i in f];center=sum(pts,Vector((0,0,0)))/len(pts);dist=max([distance(center)]+[distance(x) for x in pts])
 if dist>.10:rejected.append(dist)
 else:faces.append(f)
assert len(faces)>.94*len(q['F']),(len(faces),len(q['F']),max(rejected,default=0))
new=bpy.data.meshes.new(old.name+' native sky trim 1253')
new.from_pydata(V,[],faces);new.update()
for m in old.materials:new.materials.append(m)
layers=[(u,new.uv_layers.new(name=u.name)) for u in old.uv_layers]
maxdist=0
for f in new.polygons:
 _,_,ix,dist=tree.find_nearest(f.center);assert ix is not None
 maxdist=max(maxdist,dist)
 src=old.polygons[ix];f.material_index=src.material_index;f.use_smooth=src.use_smooth
 coords=[oldv[i] for i in src.vertices];loops=list(src.loop_indices)
 for li,vi in zip(f.loop_indices,f.vertices):
  w=poly_3d_calc(coords,V[vi])
  for a,b in layers:
   uv=sum((a.data[j].uv*wi for j,wi in zip(loops,w)),Vector((0,0)))
   b.data[li].uv=uv
assert maxdist<.1,maxdist
def mode(m):
 o.data=old;prev(m)
 if m=='dusk' and os.getenv('BUND_NATIVE_TRIM','1')=='1':o.data=new
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'native-trim-1253-scene-public.json').write_text(json.dumps({'object':o.name,'oldFaces':len(old.polygons),'trimmedFaces':len(new.polygons),'maxDistanceToOriginalPlaneM':maxdist,'discardedConcaveFanTriangles':len(rejected),'maxDiscardedDistanceM':max(rejected,default=0.),'uvLayers':len(layers),'mode':'dusk experimental'},indent=2))
print('1253 native trim',o.name,len(new.polygons),maxdist,'discarded',len(rejected),flush=True)
