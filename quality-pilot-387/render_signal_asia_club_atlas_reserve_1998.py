"""Actual exact held-out calibrated camera cropped around modeled historic
wall plane. Render-only settings use bounded textures and fixed exposure."""
import bpy,numpy as np,json,sys
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';R=J/'signal-near-rail-1967';D=json.loads((R/'asia-club-training-camera-private.json').read_text());Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');g=sys.argv[-3];i=int(sys.argv[-2]);variant=sys.argv[-1];assert i in [52,53];a=D[g];C=Q['C'][i];A=np.array(a['frame'][str(i)]);K=np.array(a['K']);V=np.array(a['vertices']);s=bpy.context.scene;cam=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
frame=np.array([w(v)for v in A]);cam.location=w(C);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=K[0,0]*36/1500
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.render.use_persistent_data=False;s.render.resolution_x=1500;s.render.resolution_y=1125;s.render.resolution_percentage=50
co=(V-C)@A.T;uv=(co[:,:2]/co[:,2,None]*K[0,0]+K[:2,2])*.5;x,y=np.maximum(np.floor(uv.min(0)-18).astype(int),0);X,Y=np.minimum(np.ceil(uv.max(0)+18).astype(int),[750,562]);s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/750;s.render.border_max_x=X/750;s.render.border_min_y=1-Y/562;s.render.border_max_y=1-y/562
s.render.filepath=str(R/f'asia-club-wall{g}-reserve{i}-{variant}-render-private.png');bpy.ops.render.render(write_still=True)
(R/f'asia-club-wall{g}-reserve{i}-{variant}-crop-private.json').write_text(json.dumps({'crop':[int(x),int(y),int(X),int(Y)],'full':[750,562],'sourceRow':i,'variant':variant},indent=2))
