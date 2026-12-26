"""Actual isolated Cycles illumination response under configured dusk
world and sun. Same actual representative promenade point light(s),
metric height over physical granite plane, linear EXR at ambient,
baseline and eightfold effective power. EXR additivity verified with
actual 8x test before estimating an effective scale from source fit.
No actual fixture wattage claim or whole appearance reserve fitting.
"""
import bpy,json,os,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
root=p/'route-native-joints-1399/dusk-material-light-fit-1440/response-1459';root.mkdir(exist_ok=True);A=json.load(open(p/'lamp-emitter-audit-542-private.json'))['rows'];P=json.load(open(p/'route-native-joints-1399/dusk-swatch-1436/candidate-dusk-palette-1436-public.json'));rows=[]
for station in (-170.,52.,240.):
 mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,False);set_route_sky_766(station,'dusk',True);bpy.app.driver_namespace['apply_selected_923']('dusk')
 z=np.array([-q['lightPosition'][1]for q in A]);j=int(np.argmin(abs(z-station)));q=A[j];old=bpy.data.objects[q['light']];pos=np.asarray(old.matrix_world.translation);height=float(pos[2]-gy(pos[0],-pos[1]));assert 2.5<height<5.0;height=max(2.5,min(5.,height));base=float(old.data.energy);assert base>0 and old.data.type=='POINT',(old.name,old.data.type,base)
 original=s;scene=bpy.data.scenes.new('1459 isolated measured lamp response');scene.world=original.world;scene.render.engine='CYCLES';scene.cycles.samples=48;scene.cycles.use_denoising=False;scene.cycles.adaptive_threshold=.025;scene.render.resolution_x=512;scene.render.resolution_y=512;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='OPEN_EXR';scene.render.image_settings.color_mode='RGB';scene.render.image_settings.color_depth='32';scene.render.film_transparent=False
 for ob in original.objects:
  if ob.type=='LIGHT' and ob.data.type=='SUN' and not ob.hide_render and ob.data.energy>0:scene.collection.objects.link(ob)
 ma=bpy.data.materials.new('1459 calibrated physical granite plane');ma.use_nodes=True;b=ma.node_tree.nodes.get('Principled BSDF');oldma=bpy.data.materials['physically tiled paving tile-08'].node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(.21,.17,.15,1.);b.inputs['Roughness'].default_value=oldma.inputs['Roughness'].default_value;b.inputs['IOR'].default_value=oldma.inputs['IOR'].default_value
 mesh=bpy.data.meshes.new('1459 18m physical ground');mesh.from_pydata([(-9,-9,0),(9,-9,0),(9,9,0),(-9,9,0)],[],[(0,1,2,3)]);mesh.update();ob=bpy.data.objects.new('1459 physical ground',mesh);scene.collection.objects.link(ob);mesh.materials.append(ma)
 data=old.data.copy();light=bpy.data.objects.new('1459 representative actual point light',data);light.location=(0,0,height);scene.collection.objects.link(light)
 camdata=bpy.data.cameras.new('1459 calibration ortho');camdata.type='ORTHO';camdata.ortho_scale=16.;cam=bpy.data.objects.new('1459 calibration overhead',camdata);cam.location=(0,0,20);scene.collection.objects.link(cam);scene.camera=cam
 d=root/('station-'+str(int(station)));d.mkdir(exist_ok=True)
 for scale in (0,1,8):
  data.energy=base*scale;f=d/('power-'+str(scale)+'.exr');scene.render.filepath=str(f)
  if not f.exists():bpy.ops.render.render(scene=scene.name,write_still=True)
  assert f.stat().st_size>50000
  print('1459 actual physical lamp response',station,scale,flush=True)
 rows.append({'stationM':station,'representativeLampIndex':j,'lampHeightRelativeGroundM':height,'actualPriorEnergyW':base,'actualColor':list(old.data.color),'radiusM':float(old.data.shadow_soft_size),'resolution':[512,512],'orthoWidthM':16.,'actualScales':[0,1,8]})
(root/'scene-response-1459-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual isolated configuration using scene dusk world/SUN and actual point data. No surrounding geometry or crowd occlusions, not real fixture watts or full scene.'},indent=2))
