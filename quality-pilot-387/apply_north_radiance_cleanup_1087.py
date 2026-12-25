"""Dusk-only targeted cut of the actual fixed north radiance mesh, retaining
its trustworthy local triangles and unchanged source RGB. Remove legacy
near lamp and long stretched fragments. Original mesh and material remain
reversible, no change to solid architecture or user navigation."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-context-1016/legacy-projection-1072/cleanup-1086';d=np.load(p/'north-clean-1086-private.npz');W=d['world'];T=d['T'];UV=d['uv'];old=bpy.data.objects['fixed longitudinal city north'];assert old.type=='MESH';ma=old.data.materials[0].copy();ma.name='1087 trimmed north native far-city radiance';tex=next(q for q in ma.node_tree.nodes if q.type=='TEX_IMAGE');tex.image=bpy.data.images.load(str(p/'north-color-clean-1086-private.png'),check_existing=True)
M=bpy.data.meshes.new('1087 geometry-gated northern radiance');M.from_pydata((W[:,[0,2,1]]*[1,-1,1]).tolist(),[],T.tolist());M.update();o=bpy.data.objects.new('1087 geometry-gated fixed longitudinal city north',M);bpy.context.collection.objects.link(o);M.materials.append(ma);uv=M.uv_layers.new(name='UVMap');uv.data.foreach_set('uv',UV.reshape(-1,2).ravel());o.visible_shadow=False
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);original_visible=not old.hide_render;on=mode=='dusk' and original_visible
 if on:old.hide_render=True
 o.hide_render=not on;o.hide_viewport=not on
 (p/'visibility-1087-public.json').write_text(json.dumps({'mode':mode,'originalRenderVisibleBeforeReplacement':original_visible,'candidateEnabled':on,'limits':'A viewport ray hit alone is not evidence of render visibility.'},indent=2))
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1087-public.json').write_text(json.dumps({'originalObject':old.name,'candidateTriangles':len(T),'mode':'dusk only','limits':'Actual 1072 source mesh with 1086 world geometry filtering and source atlas alpha repair. Original and all solid geometry retained. Actual validation required.'},indent=2));print('1087 radiance triangles',len(T),flush=True)
# Corrected diagnosis: original legacy mesh may be render-hidden; actual
# no-projection A/B confirms active 463 source layer carries the ghost.
# Use exact active source alpha repair in this queued comparison instead of
# revealing a dormant layer. Original visibility state is logged above.
exec(compile((Path.cwd()/'quality-pilot-387/apply_active_north_lamps_1095.py').read_text(),'active_lamp_alpha','exec'),{'__name__':'__main__'})
