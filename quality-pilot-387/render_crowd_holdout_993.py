"""Actual Cycles matched holdout with a crowd-only object ID pass.
Source image excluded from synthetic placement and never projected here."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
d=p/'route-crowd-993-actual';d.mkdir(exist_ok=True);rows={q['key']:q for q in json.load(open(p/'route-crowd-990/crowd-holdouts-993-private.json'))};k=sys.argv[sys.argv.index('--')+1];q=rows[k];variant=os.environ.get('BUND_CROWD_VARIANT','base')
C=np.array(q['cameraWorldM']);R=Matrix(q['R']);s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=18;s.cycles.adaptive_threshold=.042;W,H=q['resolution'];s.render.resolution_x=W;s.render.resolution_y=H;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));s.view_layers[0].use_pass_object_index=True;outs=add_passes();n=s.node_tree.nodes;l=s.node_tree.links;rl=next(x for x in n if x.type=='R_LAYERS');out=n.new('CompositorNodeOutputFile');out.label='crowd-id';out.format.file_format='OPEN_EXR';out.format.color_mode='RGB';out.format.color_depth='32';out.file_slots[0].path='crowd-id-';l.new(rl.outputs['IndexOB'],out.inputs[0]);outs.append(out)
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,False);set_route_sky_766(C[2],'dusk',True);bpy.app.driver_namespace['apply_selected_923']('dusk')
for o in bpy.data.objects:o.pass_index=0
for o in bpy.data.objects:
 if not o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','991 anonymous')) or not o.instance_collection:continue
 o.pass_index=991
 for x in o.instance_collection.all_objects:
  if x.type=='MESH':x.pass_index=991
cam=s.camera;cam.location=M@Vector(C);cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fovDeg']/2)));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000
f=d/(k+'-'+variant+'.png');s.render.filepath=str(f);pass_path(outs,d/(k+'-'+variant));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000
(d/(k+'-'+variant+'-report.json')).write_text(json.dumps({'case':k,'variant':variant,'actual':True,'cameraWorldM':C.tolist(),'resolution':[W,H],'seconds':time.time()-t,'limits':'Whole-photo withheld source camera. Synthetic crowd, no exact person correspondence.'},indent=2))
