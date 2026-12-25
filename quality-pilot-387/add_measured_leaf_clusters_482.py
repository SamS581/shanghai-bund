"""Add real CC0 botanical leaf/branch templates only at measured, supported
vegetation voxel positions inside fitted canopy envelopes. No leaf clouds or
unanchored billboard images outside measured volume."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Euler,Vector
p=Path.cwd()/'quality-pilot-387';A=p/'assets/mature-tree-475';src=A/'jacaranda_tree_1k.blend';a=np.load(p/'measured-leaf-clusters-482.npz');P=a['positions'];support=a['support']
names=['jacaranda_tree_leaves_a_LOD0','jacaranda_tree_leaves_b_LOD0','jacaranda_tree_leaves_c_LOD0']
with bpy.data.libraries.load(str(src),link=False) as (avail,target):assert all(n in avail.objects for n in names);target.objects=names
templates=[]
for i,o in enumerate(target.objects):
 o.hide_render=False;o.hide_viewport=False;co=bpy.data.collections.new('measured foliage twig template 482 '+str(i));co.objects.link(o);bb=np.array([list(v) for v in o.bound_box]);extent=bb.max(0)-bb.min(0);co.instance_offset=tuple((bb.max(0)+bb.min(0))/2);templates.append((co,extent))
for im in bpy.data.images:
 if not im.name.startswith('jacaranda_tree_') or im.source!='FILE' or im.packed_file:continue
 f=A/'textures'/Path(im.filepath).name;assert f.is_file();im.filepath=str(f);im.reload();im.pack()
# Exact measured voxel centers, deterministic random orientation/size within
# a 0.8m spacing. The 3D twig with alpha-tested leaves is not a billboard.
rng=np.random.default_rng(482)
for i,(x,y,z) in enumerate(P):
 t=int(rng.integers(len(templates)));co,extent=templates[t];o=bpy.data.objects.new(f'measured leaf cluster 482-{i:05d}',None);bpy.context.collection.objects.link(o);o.instance_type='COLLECTION';o.instance_collection=co
 # Keep centers exact; minor angular variation preserves 3D depth.
 o.location=(float(x),-float(z),float(y));w=float(rng.uniform(.7,1.02));s=w/max(extent[0],extent[1]);o.scale=(s,s,s);o.rotation_euler=Euler((float(rng.uniform(-.35,.35)),float(rng.uniform(-.35,.35)),float(rng.uniform(0,2*math.pi))),'XYZ')
rep={'actualCrossSupportedClusterCenters':len(P),'uniqueGeometryTemplates':len(templates),'medianIndependentCamerasPerCenter':float(np.median(support)),'source':'Poly Haven Jacaranda Tree CC0; measured positions from train-only Mapillary stereo','limits':'Positions measured in 0.5m voxels, twig appearance is an open botanical analogue. Validate actual static region and sky visibility.'};(p/'measured-leaf-clusters-482-applied.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-482-measured-leaf-candidate.blend'))
