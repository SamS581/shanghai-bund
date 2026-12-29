"""Prepare the independently licensed CC0 Poly Haven Jacaranda proxy as a
bounded reusable asset for a source-constrained broadleaf tree trial.
Official source https://polyhaven.com/a/jacaranda_tree, Rico Cilliers/Rob
Tuytel, CC0. This is not a verified Shanghai species or exact scanned tree.
Only asset-only Blender process, not a loaded city scene."""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'restore/tree-source';bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False);bpy.ops.import_scene.gltf(filepath=str(R/'jacaranda_tree_1k.gltf'));obs=[o for o in bpy.context.scene.objects if o.type=='MESH'];assert obs
for o in obs:bpy.context.view_layer.objects.active=o;o.select_set(True)
o=obs[0]
if len(obs)>1:bpy.context.view_layer.objects.active=o;bpy.ops.object.join()
bpy.ops.object.transform_apply(location=False,rotation=True,scale=True)
initial=len(o.data.polygons);print('Imported source polygons',initial,flush=True)
# 3.8 million triangle LOD0 source: preserve UV material with bounded collapse.
mod=o.modifiers.new('Distant perspective-preserving decimation','DECIMATE');mod.decimate_type='COLLAPSE';mod.ratio=.13;mod.use_collapse_triangulate=True;bpy.ops.object.modifier_apply(modifier=mod.name)
print('Reduced polygons',len(o.data.polygons),flush=True)
for m in o.data.materials:
 if not m or 'leaves' not in m.name:continue
 N,L=m.node_tree.nodes,m.node_tree.links;p=N.get('Principled BSDF');assert p
 a=N.new('ShaderNodeTexImage');a.image=bpy.data.images.load(str(R/'textures/jacaranda_tree_leaves_alpha_1k.png'),check_existing=True);a.image.colorspace_settings.name='Non-Color';L.new(a.outputs['Color'],p.inputs['Alpha'])
 if hasattr(m,'surface_render_method'):m.surface_render_method='DITHERED'
 # Cutout leaf surface, mild translucent backlight from physically shaded color.
 p.inputs['Roughness'].default_value=.7
o.name='CC0 Poly Haven Jacaranda source proxy reduced';V=np.asarray([list(o.matrix_world@v.co)for v in o.data.vertices]);bounds=[V.min(0).tolist(),V.max(0).tolist()]
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/'jacaranda_proxy_reduced.blend'))
(R/'jacaranda_proxy_reduced-metrics.json').write_text(json.dumps(dict(source='https://polyhaven.com/a/jacaranda_tree',license='CC0',authors='Rico Cilliers and Rob Tuytel',initialPolygons=initial,reducedPolygons=len(o.data.polygons),bounds=bounds,materialNames=[m.name for m in o.data.materials],limits='Reduced licensed Jacaranda proxy, not source tree species verification.'),indent=2))
