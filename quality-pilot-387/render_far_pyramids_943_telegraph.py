"""Actual matched independent dusk pairs and separate pedestrian-height
day/night physical scenes. Preserve predeclared masks; no image compositing."""
import bpy,sys,time,json,numpy as np,math
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';d=p/'west-far-pyramids-943-actual';src=(p/'render_route_radiance_527.py').read_text()
exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'route_sky','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
cases=json.load(open(p/'telegraph-facade-901-actual/cases-private.json'));args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [];eyeMode=next((k for k in args if k in ['day','night']),None)
if eyeMode:
 z=270.;E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);x=float(np.interp(z,E[:,0],E[:,1]))-.65;C=np.array([x,gy(x,z)+1.65,z]);assert np.interp(z,E[:,0],E[:,2])<=-.65<=np.interp(z,E[:,0],E[:,3]);R=np.array(cases[0]['R']);cases=[dict(C=C.tolist(),R=R.tolist(),station='eye',fov=72.)]
old=json.load(open(p/'telegraph-front-889/old-894-hide-private.json'));new=[o for o in bpy.data.objects if o.name.startswith('894 ')];assert old and new
generic=bpy.data.objects['solid building 178408810'];coords={key:np.array(generic[f'894 {key}Coordinates'],dtype='f4') for key in ['old','new']}
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes();report=[]
for k in cases:
 if not eyeMode and args and str(k['station']) not in args:continue
 mode=eyeMode or 'dusk';C=Vector(k['C']);R=Matrix(k['R']);mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,mode=='day');set_route_sky_766(float(C.z),mode,True)
 for o in bpy.data.objects:
  if not eyeMode and o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor')):o.hide_render=True
 for m in bpy.data.materials:
  if not m.use_nodes:continue
  for node in m.node_tree.nodes:
   if node.type=='VALUE' and node.name=='840 native day fixed facade':node.outputs[0].default_value=float(mode=='day')
   if node.type=='VALUE' and node.name.startswith('894 observed '):node.outputs[0].default_value=float(node.name.endswith(' '+mode))*node.get('modeWeight',.8)
   if node.type=='VALUE' and node.name=='894 physical night intensity':node.outputs[0].default_value=node.get('nightWeight',0.) if mode=='night' else 0.
   if node.type=='VALUE' and node.name=='942 fixed native dusk':node.outputs[0].default_value=.72 if mode=='dusk' else 0.
 for variant in ['new']:
  for name,hidden in old.items():bpy.data.objects[name].hide_render=True if variant=='new' else hidden
  for o in new:o.hide_render=variant=='base'
  generic.data.vertices.foreach_set('co',coords['new' if variant=='new' else 'old']);generic.data.update();generic.hide_render=False
  cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(k['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
  name=f"{k['station']}-{variant}-{mode}";file=d/(name+'.png');bpy.context.view_layer.update();s.render.filepath=str(file);pass_path(outs,d/name);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
  report.append({'case':name,'actual':True,'mode':mode,'candidate':variant=='new','walkingEye':bool(eyeMode),'seconds':time.time()-t});(d/f"report-{k['station']}-{mode}-public.json").write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
