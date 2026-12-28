"""Matched actual lower-plaza local reserve views, no material edit at render."""
import bpy,numpy as np,sys
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;cam=s.camera;i=int(sys.argv[-2]);v=sys.argv[-1];assert i in (64,66)
def w(p):return Vector((p[0],-p[2],p[1]))
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;cam.location=w(C[i]);frame=np.array([w(p)for p in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
box=[390,320,900,600]if i==64 else[440,340,900,600];x,y,X,Y=box;s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
s.render.filepath=str(R/f'lower-plaza-reserve{i}-native-tiles-{v}-private.png');bpy.ops.render.render(write_still=True)
