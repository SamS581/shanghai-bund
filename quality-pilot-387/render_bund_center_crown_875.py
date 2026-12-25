"""Actual old-v-new physical tower isolated in two matched held-out
dusk cameras. A separate eye-height day view checks translated perspective."""
import bpy,sys,time,json,numpy as np,math
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';d=p/'bund-center-875-actual';src=(p/'render_route_radiance_527.py').read_text()
exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'route_sky','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
exec(compile((p/'inspect_south_plaza_trees_876.py').read_text(),'vegetation audit','exec'),{'__name__':'__main__'})
if not (p/'bund-center-871/neighbor-audit-883-public.json').exists():exec(compile((p/'audit_bund_center_neighbors_883.py').read_text(),'neighbor attribution','exec'),{'__name__':'__main__'})
cases=json.load(open(d/'cases-private.json'));args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [];eyes='day' in args
if eyes:
 z=190.;E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);x=float(np.interp(z,E[:,0],E[:,1]))-.60;C=np.array([x,gy(x,z)+1.65,z]);assert np.interp(z,E[:,0],E[:,2])<=-.60<=np.interp(z,E[:,0],E[:,3]);R=np.array(cases[0]['R']);cases=[dict(C=C.tolist(),R=R.tolist(),station='eye',fov=76.)]
old=bpy.data.objects['solid building ovt-84cb5149-611f-4985-b284-d4579d593c69'];new=[o for o in bpy.data.objects if o.name.startswith('873 ')];assert new
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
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
   if m.name.startswith('873 ') and node.type=='BSDF_PRINCIPLED' and max(node.inputs['Emission Color'].default_value[:3])>.1:
    # native capture shows unlit crown here; only faint office windows.
    node.inputs['Emission Strength'].default_value=.22 if mode=='dusk' and 'occupied' in m.name else 0.
 for variant in (['new'] if eyes else ['base','new']):
  old.hide_render=variant=='new'
  for o in new:o.hide_render=variant=='base'
  cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(k['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000;name=f"{k['station']}-{variant}-{mode}";file=d/(name+'.png');bpy.context.view_layer.update();s.render.filepath=str(file);pass_path(outs,d/name);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
  report.append({'case':name,'actual':True,'mode':mode,'candidate':variant=='new','walkingEye':eyes,'seconds':time.time()-t});(d/f"report-{k['station']}-public.json").write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
