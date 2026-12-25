"""Actual daylight close crop of the same anonymous scan placement and camera.
Only linked scan LOD differs, same PBR material roughness, physical lighting and
camera geometry. No source-person reconstruction beyond licensed scan."""
import bpy,json,time,sys,math,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_physical_mode','exec'))
exec(compile((p/'mode_physical_switch_504.py').read_text(),'optional_modes','exec'))
variant=sys.argv[sys.argv.index('--')+1];qa=p/'visitor-close-513'/variant;qa.mkdir(parents=True,exist_ok=True)
mode_setup('day');apply_optional_mode('day',enable_near=True,enable_day_ground=True)
z=229.18;x=float(np.interp(z,zv,xv));P=[x,gy(x,z)+1.65,z];q=refs['east'];R=Quaternion(q['quatWXYZ']).to_matrix();cam=s.camera;cam.location=M@Vector(P);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.clip_end=5000
s.render.resolution_x=s.render.resolution_y=896;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=.54;s.render.border_max_x=.96;s.render.border_min_y=.0;s.render.border_max_y=.57;s.cycles.samples=40;s.cycles.adaptive_threshold=.025;s.cycles.use_denoising=False
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes();pass_path(outnodes,qa);s.render.filepath=str(qa/'actual.png');t=time.time();bpy.ops.render.render(write_still=True);assert (qa/'actual.png').stat().st_size>10000
(qa/'report.json').write_text(json.dumps({'variant':variant,'source':'actual physical render','camera':'same z229 east, daylight, fixed render border','seconds':time.time()-t,'resolution':list(bpy.data.images['Render Result'].size)},indent=2))
