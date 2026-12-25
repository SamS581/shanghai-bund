"""Actual independent CC0 oblique source camera, same lighting and renderer
for both earlier geometry and six-shaft native candidate. Whole-photo
colors have never influenced atlas. Street level only, not walk proof."""
import bpy,json,time,math,sys,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
d=p/'hsbc-native-day-845-actual';d.mkdir(exist_ok=True);r=json.load(open(p/'hsbc-native-day-838/oblique-844-calibration.json'));assert r['accepted']
key='native843' if bpy.data.objects.get('landmark 178407325 843 2 shaft 0') else 'baseline'
C=np.array(r['worldCameraM']);R=Matrix(r['worldToCamera']);mode_setup('day');apply_optional_mode('day',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,True);sky=set_route_sky_766(C[2],'day',True)
for mat in bpy.data.materials:
 if mat.use_nodes:
  for node in mat.node_tree.nodes:
   if node.type=='VALUE' and node.name=='840 native day fixed facade':node.outputs[0].default_value=1.
cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*r['K'][0][0]/1500.;cam.data.shift_x=cam.data.shift_y=0;cam.data.clip_end=5000
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.cycles.samples=24;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.04;s.render.use_persistent_data=False
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_auxiliary','exec'));outs=add_passes();pass_path(outs,d/key)
bpy.context.view_layer.update();s.render.filepath=str(d/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True)
(d/(key+'-report.json')).write_text(json.dumps({'variant':key,'actual':True,'worldCameraM':C.tolist(),'resolution':[900,600],'seconds':time.time()-t,'sourceCalibrationReservedMedianPxAt1500':r['reservedMedianPx'],'limitations':'Independent photograph, approximate calibrated street-level camera; no source color in atlas. Geometry response at this oblique angle, not pedestrian-route proof.'},indent=2))
