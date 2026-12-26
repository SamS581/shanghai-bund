"""Actual 900x600 held-out water tests (same settings before/after).
Water location unchanged. Satin candidate selected for multi-scale
reflection appearance, not lower fine-grained RGB error in fit image.
No scene promotion until reserve and translated view results.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-water-reflection-1689';s=bpy.context.scene;cam=s.camera
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array(cfg['targetXYZ'])-c0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
terrain=bpy.data.objects['1656 continuous graded mapped terrain'];idx=next(i for i,m in enumerate(terrain.data.materials)if m and 'Huangpu water' in m.name);old=terrain.data.materials[idx];alt=bpy.data.materials['1689 physical Huangpu satin-ripple']
old_sampling=s.world.cycles.sampling_method;old_map=s.world.cycles.sample_map_resolution;old_tree=s.cycles.use_light_tree;old_simplify=s.render.use_simplify;old_limit=s.cycles.texture_limit_render
# Camera-local memory bounds. Same settings for both comparison sides, restore
# before saving. 2048 retains the native 1800px skyline crops.
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';hidden=[]
for ob in s.objects:
 if ob.type=='MESH' and not ob.hide_render and ob.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):
  ob.hide_render=True;hidden.append(ob)
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
rows=[]
for label,c,mat in [('source62-base',C[62],old),('source62-satin',C[62],alt),('source70-base',C[70],old),('source70-satin',C[70],alt),('source65-base',C[65],old),('source65-satin',C[65],alt),('walk-satin',c0,alt),('walk-translated-satin',c0+[-.45,0,-4.],alt)]:
 terrain.data.materials[idx]=mat;cam.location=w(c);cam.rotation_euler=(w(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/f'{label}-full.png');st=time.time();bpy.ops.render.render(write_still=True);rows.append({'view':label,'seconds':time.time()-st})
 (O/'water-reflection-full-public.json').write_text(json.dumps({'fitCamera':65,'reserveCameras':[62,70],'suppressedWestMeshesForEastRender':len(hidden),'sameSettingsSamples':10,'textureLimit':2048,'rendered':rows,'limits':'Same modeled 3D skyline and unchanged physical water geometry. Water shader variant only; west-behind-camera meshes suppressed during all east-facing tests and restored before candidate save. Inferred wave normals, not exact moving water survey.'},indent=2))
s.render.use_persistent_data=False
for ob in hidden:ob.hide_render=False
s.world.cycles.sampling_method=old_sampling;s.world.cycles.sample_map_resolution=old_map;s.cycles.use_light_tree=old_tree;s.render.use_simplify=old_simplify;s.cycles.texture_limit_render=old_limit
terrain.data.materials[idx]=alt;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-water-satin-1689.blend'))
