"""Actual whole-photo reserve and translated walking-eye wide-side crowd.
Preserve original architecture pass indices, assign ONLY crowd instances
a fresh distinct Object Index for exact aggregate occupancy evaluation."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
d=p/'visible-density-1461-actual';d.mkdir(exist_ok=True);rows={q['key']:q for q in json.load(open(p/'wide-edge-crowd-1180/wide-holdouts-1182-private.json'))};variant='base';E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);keys=sys.argv[sys.argv.index('--')+1:]
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));s.view_layers[0].use_pass_object_index=True;outs=add_passes();n=s.node_tree.nodes;l=s.node_tree.links;rl=next(x for x in n if x.type=='R_LAYERS');out=n.new('CompositorNodeOutputFile');out.label='crowd-id';out.format.file_format='OPEN_EXR';out.format.color_mode='RGB';out.format.color_depth='32';out.file_slots[0].path='crowd-id-';l.new(rl.outputs['IndexOB'],out.inputs[0]);outs.append(out)
for k in keys:
 if k in rows:
  q=rows[k];C=np.array(q['cameraWorldM']);R=Matrix(q['R']);W,H=q['resolution'];fov=q['fovDeg'];matched=True
 else:
  assert k in ('north-eye-dusk','central-west-eye-dusk')
  z=-175. if k.startswith('north') else 55.;x=float(np.interp(z,E[:,0],E[:,1]))+.4;C=np.array([x,gy(x,z)+1.65,z]);target=np.array([110.,9.,-620.] if k.startswith('north') else [-65.,7.,z+8.]);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));W,H=768,512;fov=83.;matched=False
 for variant in ('base','visible-density'):
  s.render.resolution_x=W;s.render.resolution_y=H
  os.environ['BUND_VISIBLE_DENSITY']='1' if variant=='visible-density' else '0';mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,False);set_route_sky_766(C[2],'dusk',True);bpy.app.driver_namespace['apply_selected_923']('dusk')
  cam=s.camera;cam.location=M@Vector(C);activity=bpy.app.driver_namespace.get('activity_lod_1446');baseLOD=activity(cam.location,True) if activity else 0;densityLOD=bpy.app.driver_namespace.get('density_lod_1461');extraLOD=densityLOD(cam.location) if densityLOD else 0
  marker=32760
  for o in bpy.data.objects:
   if not o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','1181 anonymous','1461 anonymous')) or not o.instance_collection:continue
   o.pass_index=marker
   for x in o.instance_collection.all_objects:
    if x.type=='MESH':x.pass_index=marker
  cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(fov/2)));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
  f=d/(k+'-'+variant+'.png');rp=d/(k+'-'+variant+'-report.json');
  if f.exists() and rp.exists() and f.stat().st_size>10000:continue
  s.render.filepath=str(f);pass_path(outs,d/(k+'-'+variant));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000
  (d/(k+'-'+variant+'-report.json')).write_text(json.dumps({'case':k,'variant':variant,'actual':True,'matchedWholePhotoHoldout':matched,'cameraWorldM':C.tolist(),'resolution':[W,H],'crowdObjectIndex':marker,'baseNearLOD':baseLOD,'extraNearLOD':extraLOD,'seconds':time.time()-t,'limits':'Aggregate anonymous crowd only. Noncrowd IDs preserved for actual source projection. No source individual correspondence, static synthetic scenario.'},indent=2))
