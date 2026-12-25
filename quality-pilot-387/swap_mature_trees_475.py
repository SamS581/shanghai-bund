"""Replace small-tree analog with a denser CC0 broadleaf model at identical
measured/estimated centers and approximately same envelope. Individual branch
shape and species remain unmeasured. Use a shared collection for all instances."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';a=p/'assets/mature-tree-475';src=a/'jacaranda_tree_1k.blend'
with bpy.data.libraries.load(str(src),link=False) as (avail,target):
 assert 'jacaranda_tree_LOD1' in avail.objects;target.objects=['jacaranda_tree_LOD1']
o=target.objects[0];assert o.type=='MESH';co=bpy.data.collections.new('shared mature CC0 botanical geometry 475');co.objects.link(o);o.name='shared jacaranda LOD1 full foliage';o.hide_render=False;o.hide_viewport=False
for im in bpy.data.images:
 if not im.name.startswith('jacaranda_tree_') or im.source!='FILE':continue
 f=a/'textures'/Path(im.filepath).name;assert f.is_file(),f;im.filepath=str(f);im.reload();im.pack()
# All instances share same mesh, no per-instance copies. Root defined from
# source bounds; preserve original tree center and base ground elevation.
bb=np.asarray([list(x) for x in o.bound_box]);mn=bb.min(0);mx=bb.max(0);extent=mx-mn;ctr=(mn+mx)/2;co.instance_offset=(ctr[0],ctr[1],mn[2])
rows=[]
for obj in bpy.data.objects:
 if obj.type!='EMPTY' or not obj.instance_collection or obj.instance_collection.name!='private instancing source tree small 02':continue
 if not obj.name.startswith(('aerial-supported botanical analogue','roadside botanical tree','north roadside botanical estimate')):continue
 old=np.asarray(obj.scale);desired=np.array([4.6*old[0],4.6*old[1],4.8*old[2]])
 # Keep previous size and center; model's silhouette is major change.
 obj.instance_collection=co;obj.scale=tuple(desired/extent)
 rows.append({'name':obj.name,'heightM':float(desired[2]),'canopyWidthM':float(desired[0]),'measuredAerialCenter':obj.name.startswith('aerial-supported')})
rep={'asset':'Jacaranda Tree / Poly Haven; Rico Cilliers, Rob Tuytel; CC0','assetPage':'https://polyhaven.com/a/jacaranda_tree','sourceDimensionsM':extent.tolist(),'sharedMeshPolygons':len(o.data.polygons),'instanceCount':len(rows),'instances':rows,'limits':'Species and branch shape botanical analogue, not survey; original route center, yaw and approximate envelope preserved.'};(p/'mature-tree-475-scene-report.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='instances'},flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-475-mature-tree-candidate.blend'))
