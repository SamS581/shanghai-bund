"""Source-clustered vegetation with a high-detail reusable CC0 broadleaf
proxy. Existing inferred hull is hidden only in this trial. The specific
species and root locations are not verified. Original source and license:
https://polyhaven.com/a/jacaranda_tree, Rico Cilliers and Rob Tuytel."""
import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';A=Path.cwd()/'restore/tree-source'
def build(dense=False, widen=1.0):
 D=json.load(open(R/'original-corridor-third-asset-tree-layout-private.json'));M=json.load(open(A/'jacaranda_proxy_reduced-metrics.json'));s=bpy.context.scene;bounds=np.array(M['bounds']);span=bounds[1]-bounds[0];assert M['license']=='CC0' and M['reducedPolygons']<600000
 for n in ('2004 third physically contiguous source canopy envelope','2004 third real source foliage cell leaf mesh','2004 third dense surface botanical leaf facets','2004 third physically grounded modeled mature tree branches'):
  o=bpy.data.objects.get(n)
  if o:o.hide_render=True;o.hide_set(True)
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
 with bpy.data.libraries.load(str(A/'jacaranda_proxy_reduced.blend'),link=False) as (src,dst):dst.objects=[n for n in src.objects if n.startswith('CC0 Poly Haven Jacaranda source proxy reduced')]
 assert len(dst.objects)==1 and dst.objects[0] is not None
 ob=dst.objects[0];col=bpy.data.collections.new('2004 CC0 reusable broadleaf proxy');col.objects.link(ob);out=[];leafCol=None;leafFaces=0
 if dense:
  # Preserve licensed leaf-card shapes and UVs while adding rotated foliage
  # layers on the source-constrained mature crown; don't duplicate trunks.
  src=ob.data;leafIds={j for j,m in enumerate(src.materials) if m and 'leaves' in m.name};assert leafIds
  polys=[p for p in src.polygons if p.material_index in leafIds]
  if len(polys)<5000:raise RuntimeError('Insufficient remaining proxy leaf faces')
  vids=np.array([list(p.vertices)for p in polys],np.int32);u,ix=np.unique(vids,return_inverse=True);V=np.asarray([src.vertices[int(i)].co[:]for i in u],np.float32);F=ix.reshape(-1,3);mesh=bpy.data.meshes.new('2004 licensed broadleaf opaque-card foliage layer');mesh.from_pydata(V.tolist(),[],F.tolist());mesh.update();mesh.materials.append(src.materials[next(iter(leafIds))]);uv=mesh.uv_layers.new(name=src.uv_layers.active.name)
  uv.data.foreach_set('uv',np.array([list(src.uv_layers.active.data[i].uv)for p in polys for i in p.loop_indices],np.float32).ravel())
  for p in mesh.polygons:p.use_smooth=True
  leafOb=bpy.data.objects.new('2004 licensed foliage-only instanced layer',mesh);leafCol=bpy.data.collections.new('2004 CC0 reusable foliage-only proxy');leafCol.objects.link(leafOb);leafFaces=len(mesh.polygons)
 for i,d in enumerate(D['placements']):
  x,y=d['baseXY'];pos=Vector((x,y,d['bottomSourceZ']-.18));ground=None
  for j in range(20):
   ok,l,n,ix,o,ma=s.ray_cast(deps,pos,Vector((0,0,-1)),distance=8.)
   if not ok:break
   if n.z>.65 and not any(k in o.name.lower()for k in ('leaf','foliage','canopy','visitor','wall','building','roof','tree','kiosk')):ground=float(l.z);break
   pos=l+Vector((0,0,-.025))
  if ground is None or not 3.8<d['topZ']-ground<14.0:continue
  e=bpy.data.objects.new(f'2004 district inferred broadleaf tree {i}',None);s.collection.objects.link(e);e.instance_type='COLLECTION';e.instance_collection=col;e.rotation_euler.z=d['yaw']
  # preserve believable widths while source canopy height constrains vertical scale.
  w,dep=np.array(d['crownExtentM'])*widen;sx=float(np.clip(w/span[0],.14,.55));sy=float(np.clip(dep/span[1],.14,.55));sz=float(np.clip((d['topZ']-ground)/span[2],.20,.68));e.scale=(sx,sy,sz);e.location=(x,y,ground-bounds[0,2]*sz)
  if dense:
   for l in range(3):
    g=bpy.data.objects.new(f'2004 additional mature canopy foliage {i}-{l}',None);s.collection.objects.link(g);g.instance_type='COLLECTION';g.instance_collection=leafCol;g.location=e.location;g.rotation_euler.z=d['yaw']+(l+1)*.98;g.scale=(sx*(.84+.075*l),sy*(.84+.075*l),sz*(.88+.045*l))
  out.append(dict(grounded=True,sourceCells=d['sourceCells'],rootInferred=d['rootInferred']))
 assert len(out)>=6
 bpy.context.view_layer.update()
 return dict(licensedProxy=M['source'],license=M['license'],assetAuthors=M['authors'],uniqueProxyPolygons=M['reducedPolygons'],foliageOnlyTriangles=leafFaces,additionalFoliageLayersPerTree=3 if dense else 0,crownHorizontalScaleMultiplier=widen,physicallyGroundedInstances=len(out),qualifiedSourceClusters=len(D['placements']),rootInferred=sum(q['rootInferred']for q in out),limits='Detailed CC0 Jacaranda asset used as unverified broadleaf visual proxy. Source captures constrain approximate crown clusters/scale, not tree species/individual branches.')
