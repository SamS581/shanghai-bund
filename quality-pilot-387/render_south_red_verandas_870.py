"""Actual matched independent dusk pair(s), and separate day walking eye.
The original and replacement are mutually exclusive. No source image
composition at render time; fully solid geometry with material-native trim."""
import bpy,sys,time,json,numpy as np,math
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';d=p/'south-red-verandas-870-actual';src=(p/'render_route_radiance_527.py').read_text()
exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'route_sky','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
exec(compile((p/'inspect_south_plaza_trees_876.py').read_text(),'vegetation audit','exec'),{'__name__':'__main__'})
cases=json.load(open(d/'cases-private.json'));args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
eyes='day' in args
if eyes:
 z=247.;E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);x=float(np.interp(z,E[:,0],E[:,1]))-.65;C=np.array([x,gy(x,z)+1.65,z]);assert np.interp(z,E[:,0],E[:,2])<=-.65<=np.interp(z,E[:,0],E[:,3]);R=np.array(cases[0]['R']);cases=[dict(C=C.tolist(),R=R.tolist(),station='eye',fov=72.)]
old=[o for o in bpy.data.objects if o.name.startswith('landmark 178408820 part ') or o.name=='solid building 178408820'];new=[o for o in bpy.data.objects if o.name.startswith('868 ')];assert old and new
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=18;s.cycles.adaptive_threshold=.045;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes();report=[]
for k in cases:
 if not eyes and args and str(k['station']) not in args:continue
 mode='day' if eyes else 'dusk';C=Vector(k['C']);R=Matrix(k['R']);mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,mode=='day');set_route_sky_766(float(C.z),mode,True)
 for o in bpy.data.objects:
  if not eyes and o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
 for m in bpy.data.materials:
  if not m.use_nodes:continue
  for node in m.node_tree.nodes:
   if node.type=='VALUE' and node.name=='840 native day fixed facade':node.outputs[0].default_value=float(mode=='day')
   if m.name.startswith('868 deep bronze') and node.type=='BSDF_PRINCIPLED':
    node.inputs['Emission Strength'].default_value=0 if mode=='day' else .7
 for variant in (['new'] if eyes else ['base','new']):
  for o in old:o.hide_render=variant=='new'
  for o in new:o.hide_render=variant=='base'
  cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(k['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
  name=f"{k['station']}-{variant}-{mode}";file=d/(name+'.png');bpy.context.view_layer.update();s.render.filepath=str(file);pass_path(outs,d/name);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
  report.append({'case':name,'actual':True,'mode':mode,'candidate':variant=='new','walkingEye':eyes,'seconds':time.time()-t});(d/f"report-{k['station']}-public.json").write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
