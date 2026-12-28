"""Render fixed training-fit projected distant tower crop in separate actual
calibrated source cameras. Same physical scene renderer and native scale;
optional full view for integration. No photo compositing."""
import bpy,numpy as np,sys,json
from pathlib import Path
from mathutils import Matrix,Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];F=json.loads((R/'missing-landward-tower-fit-private.json').read_text());s=bpy.context.scene;cam=s.camera;i=int(sys.argv[-2]);tag=sys.argv[-1];assert i in (52,53,57);B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);M=B@A.T@np.diag([1,-1,-1]);cam.location=Vector(B@C[i]);cam.rotation_euler=Matrix(M).to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=18;cam.data.shift_x=cam.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False;s.render.resolution_x=750;s.render.resolution_y=562;s.render.resolution_percentage=100
pts=np.array([v['point']for v in F.values()]);d=(pts-C[i])@A.T;uv=(d[:,:2]/d[:,2,None]*K[0,0]+K[:2,2])*[.5,562/1125];x0=max(0,int(np.floor(uv[:,0].min()-15)));x1=min(750,int(np.ceil(uv[:,0].max()+15)));y0=0;y1=135
if tag.endswith('full'):
 s.render.use_border=s.render.use_crop_to_border=False
else:
 s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x0/750;s.render.border_max_x=x1/750;s.render.border_min_y=1-y1/562;s.render.border_max_y=1-y0/562
(R/f'missing-landward-tower-render{i}-crop-private.json').write_text(json.dumps({'crop':[x0,y0,x1,y1],'renderSize':[750,562],'limits':'Fixed training triangulation projection bound, independent source camera; actual physical render.'}));s.render.filepath=str(R/f'missing-landward-tower-render{i}-{tag}-private.png');bpy.ops.render.render(write_still=True)
