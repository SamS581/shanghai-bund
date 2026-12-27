"""Unchanged CP923 dusk scene, source57 north-facing local integration reserve.
Same raw Cycles settings as restored-context candidate.
"""
import bpy,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-reintegrated-context-1941';q=json.load(open(O/'north-context-reserve57-public.json'));s=bpy.context.scene;c=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=q['W'];s.render.resolution_y=q['H'];c.data.lens=36*q['F']/q['W'];s.render.filepath=str(O/'dusk-reserve57-baseline.png');t=time.time();bpy.ops.render.render(write_still=True);print('actual dusk baseline seconds',time.time()-t,flush=True)
