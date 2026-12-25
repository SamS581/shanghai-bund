"""Actual integrated crown body native projection + measured neighbor
test, same two frozen whole-photo views. Compare to earlier physical
crown output (not initial box) so incremental changes are explicit."""
import bpy,sys,time,json,numpy as np,math
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';d=p/'bund-neighbor-958-actual';d.mkdir(exist_ok=True);src=(p/'render_route_radiance_527.py').read_text()
exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'route_sky','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
cases=json.load(open(p/'bund-center-875-actual/cases-private.json'));args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes();report=[]
for k in cases:
 if args and str(k['station']) not in args:continue
 C=Vector(k['C']);R=Matrix(k['R']);mode='dusk';mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,False);set_route_sky_766(float(C.z),mode,True)
 # Mode switches can reset legacy mesh visibility; restore explicit replacements.
 bpy.data.objects['solid building ovt-84cb5149-611f-4985-b284-d4579d593c69'].hide_render=True
 for o in bpy.data.objects:
  if o.name.startswith(('873 ','887 ','921 ','957 ')):o.hide_render=False
  if o.name=='solid building 378107180':o.hide_render=True
  if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
 for m in bpy.data.materials:
  if not m.use_nodes:continue
  for node in m.node_tree.nodes:
   if node.type=='VALUE' and node.name=='840 native day fixed facade':node.outputs[0].default_value=0.
   if node.type=='VALUE' and node.name=='885 physical native dusk body':node.outputs[0].default_value=1.
   if node.type=='VALUE' and node.name=='921 fixed native dusk':node.outputs[0].default_value=.86
   if node.type=='VALUE' and node.name=='957 fixed native dusk':node.outputs[0].default_value=.75
   if m.name.startswith('873 ') and node.type=='BSDF_PRINCIPLED' and max(node.inputs['Emission Color'].default_value[:3])>.1:node.inputs['Emission Strength'].default_value=.22 if 'occupied' in m.name else 0.
 cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(k['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000;name=f"{k['station']}-context-dusk";file=d/(name+'.png');bpy.context.view_layer.update();s.render.filepath=str(file);pass_path(outs,d/name);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 report.append({'case':name,'actual':True,'seconds':time.time()-t});(d/f"report-{k['station']}-public.json").write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
