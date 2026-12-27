"""Actual approximate night source view above the real raised promenade.
Same camera and renderer across original night and candidate. One reserved landmark
does not establish exact pose; interpretation qualitative, not pixel-accurate proof.
"""
import bpy,numpy as np,json,sys,time
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-night-heritage-material-1936';S=json.load(open(J/'signal-night-calibrated-1934/night-manual-upperpath-public.json'));tag=sys.argv[-1];assert tag in ('baseline','candidate')
s=bpy.context.scene;c=s.camera
q=next(q for q in S['poses']if q['role']=='reserve appearance');x,y,z=q['cameraCentreXYZ'];c.location=Vector((x,-z,y));R=np.asarray(q['worldToCamera']);M=np.array([[1,0,0],[0,0,-1],[0,1,0]]);c.rotation_euler=Matrix(np.column_stack([M@R[0],-M@R[1],-M@R[2]])).to_euler()
s.render.resolution_x=800;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*q['focalAt1200']/1200;c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
s.render.filepath=str(O/f'upperpath-source-{tag}.png');t=time.time();bpy.ops.render.render(write_still=True);print('actual corrected raw render',tag,time.time()-t,flush=True)
