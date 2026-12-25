"""Matched PBR night render pair, changing only the procedural generic
western building window fallback. Material-ID mask isolates affected
surfaces. Source aggregate prior is training, no matched eye photo."""
import bpy,json,time,math,sys,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
p=Path('quality-pilot-387');d=p/'west-night-window-prior-948-actual';d.mkdir(exist_ok=True)
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
cases=[('central',45.,1.,[-57,12,44]),('southern',244.,1.2,[-42,15,290])]
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=18;s.cycles.adaptive_threshold=.042;s.render.resolution_x=s.render.resolution_y=768;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));s.view_layers[0].use_pass_material_index=True;outs=add_passes();nodes=s.node_tree.nodes;l=s.node_tree.links;rl=next(x for x in nodes if x.type=='R_LAYERS');ob=nodes.new('CompositorNodeOutputFile');ob.label='mat-isolate';ob.format.file_format='OPEN_EXR';ob.format.color_mode='RGB';ob.format.color_depth='32';ob.file_slots[0].path='mat-isolate-';l.new(rl.outputs['IndexMA'],ob.inputs[0]);outs.append(ob)
for key,z,lat,target in cases:
 if args and key not in args:continue
 assert np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3]);x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=np.array([x,gy(x,z)+1.65,z]);fw=np.array(target)-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]))
 mode_setup('night');apply_optional_mode('night',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,False);set_route_sky_766(z,'night',True);bpy.app.driver_namespace['apply_selected_923']('night')
 primary=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky');primary.image=bpy.data.images.load(str(p/'night-west-783/night-sky-west-786.png'),check_existing=True)
 affected=[ma for ma in bpy.data.materials if ma.use_nodes and ma.node_tree.nodes.get('947 prior toggle')]
 assert len(affected)==2
 for ma in bpy.data.materials:ma.pass_index=0
 for ma in affected:ma.pass_index=947
 cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(78/2)));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
 rows=[]
 for name in ['base','candidate']:
  for ma in affected:ma.node_tree.nodes['947 prior toggle'].outputs[0].default_value=float(name=='candidate')
  out=d/(key+'-'+name+'.png');s.render.filepath=str(out);pass_path(outs,d/(key+'-'+name));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);assert out.stat().st_size>10000
  rows.append({'case':key,'variant':name,'cameraWorldM':C.tolist(),'resolution':[768,768],'mode':'night','actual':True,'seconds':time.time()-t});(d/(key+'-report.json')).write_text(json.dumps(rows,indent=2));print(rows[-1],flush=True)
