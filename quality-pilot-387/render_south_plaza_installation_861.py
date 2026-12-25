"""Actual pair on frozen source camera plus day/night independent
walkable eye-height views. Added installation only toggled as a group.
Lighting mode simulated, no photoreal claim."""
import bpy,json,numpy as np,math,sys,time
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'route_sky','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));ds=install_day_proxy_804()
d=p/'south-plaza-installation-861-actual';q=json.load(open(d/'case-private.json'));r=json.load(open(p/'south-plaza-structure-856/bowl-857-public.json'));X=np.array(r['topRingCenterWorldM']);E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
cases=[dict(name='holdout-base',C=q['C'],R=q['R'],fov=q['fov'],mode='dusk',visible=False,walk=False),dict(name='holdout-physical',C=q['C'],R=q['R'],fov=q['fov'],mode='dusk',visible=True,walk=False)]
z=207.;lat=-.8;x=float(np.interp(z,E[:,0],E[:,1]))+lat;assert E[0,0]<=z<=E[-1,0] and np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3])
C=np.array([x,gy(x,z)+1.65,z]);target=X.copy();target[1]=-.8;fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw])
for mode in ['day','night']:cases.append(dict(name='eye-'+mode,C=C.tolist(),R=R.tolist(),fov=92,mode=mode,visible=True,walk=True))
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=18;s.cycles.adaptive_threshold=.045;s.render.resolution_x=s.render.resolution_y=640;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes();report=[]
add=[o for o in bpy.data.objects if o.name.startswith('859 ')];assert add
crowd={o.name:o.hide_render for o in bpy.data.objects if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor'))}
for k in cases:
 if args and k['name'] not in args:continue
 mode=k['mode'];C=Vector(k['C']);R=Matrix(k['R']);mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(ds,mode=='day');set_route_sky_766(float(C.z),mode,True)
 if mode=='night':
  primary=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky');primary.image=bpy.data.images.load(str(p/'night-west-783/night-sky-west-786.png'),check_existing=True)
 for name,hidden in crowd.items():bpy.data.objects[name].hide_render=hidden if k['walk'] else True
 for o in add:
  o.hide_render=not k['visible']
  if o.type=='LIGHT':o.data.energy=0. if mode=='day' or not k['visible'] else (65. if mode=='dusk' else 105.)
 for m in bpy.data.materials:
  if not m.use_nodes:continue
  for node in m.node_tree.nodes:
   if node.type=='VALUE' and node.name=='840 native day fixed facade':node.outputs[0].default_value=float(mode=='day')
   if m.name.startswith('859 ') and node.type=='BSDF_PRINCIPLED':
    if node.inputs.get('Emission Color') and max(node.inputs['Emission Color'].default_value[:3])>.05:
     if 'gold' in m.name or 'metal rim' in m.name:strength=.0 if mode=='day' else .32 if mode=='dusk' else .5
     else:strength=0. if mode=='day' else 1.8 if mode=='dusk' else 2.7
     node.inputs['Emission Strength'].default_value=strength
 cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(k['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 bpy.context.view_layer.update();file=d/(k['name']+'.png');s.render.filepath=str(file);pass_path(outs,d/k['name']);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 report.append({'case':k['name'],'actual':True,'cameraWorldM':list(C),'mode':mode,'walkingEnvelopeVerified':k['walk'],'visible':k['visible'],'seconds':time.time()-t,'limits':'Actual physical candidate, source-era illuminated plaza structure calibrated approximate, simulated lighting and no claim of current permanence.'});(d/'report-public.json').write_text(json.dumps(report,indent=2));print(report[-1],flush=True)
