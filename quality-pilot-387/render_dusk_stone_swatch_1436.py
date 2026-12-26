"""Small physical Cycles calibration scene using the actual configured DUSK
world and sun, same display transform and paving BRDF. Train neutral swatch
ramp; reserve independent colored swatches to verify response. User/source
appearance holdouts never read. Not a reconstructed route render."""
import bpy,json,os,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'))
exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'))
dayState=install_day_proxy_804()
root=p/'route-native-joints-1399/dusk-swatch-1436';root.mkdir(exist_ok=True)
for station in (-170.,52.,240.):
 mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,False);set_route_sky_766(station,'dusk',True);bpy.app.driver_namespace['apply_selected_923']('dusk')
 d=root/('station-'+str(int(station)));d.mkdir(exist_ok=True)
 original=s;ma=bpy.data.materials['physically tiled paving tile-08'];bs=ma.node_tree.nodes['Principled BSDF'];rough=float(bs.inputs['Roughness'].default_value);ior=float(bs.inputs['IOR'].default_value)
 # The isolated calibration uses the same world lighting/camera transform
 # but deliberately excludes local scene geometry and indirect occlusion;
 # resulting albedo is a candidate, not a measured absolute BRDF.
 scene=bpy.data.scenes.new('1436 isolated dusk granite color calibration');scene.world=original.world;scene.render.engine='CYCLES';scene.cycles.samples=80;scene.cycles.adaptive_threshold=.02;scene.cycles.use_denoising=False;scene.render.resolution_x=800;scene.render.resolution_y=600;scene.render.resolution_percentage=100
 for prop in ('view_transform','look','exposure','gamma'):
  try:setattr(scene.view_settings,prop,getattr(original.view_settings,prop))
  except Exception:pass
 scene.display_settings.display_device=original.display_settings.display_device;scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.film_transparent=False
 for ob in original.objects:
  if ob.type=='LIGHT' and ob.data.type=='SUN' and not ob.hide_render and ob.data.energy>0:scene.collection.objects.link(ob)
 cols=[([v]*3,'fit') for v in [.035,.055,.08,.12,.18,.24,.32,.42,.56,.70,.85,.98]]
 cols += [([.12,.18,.24],'reserve'),([.24,.18,.12],'reserve'),([.18,.12,.24],'reserve'),([.16,.21,.17],'reserve'),([.28,.24,.21],'reserve'),([.08,.11,.09],'reserve'),([.35,.32,.28],'reserve'),([.10,.10,.15],'reserve')]
 # 5x4 swatches, exact orthographic pixel crop, unit m, no color from
 # appearance reserve. Grid detached, original scene unaffected.
 N=5;H=4;rows=[]
 for i,(c,role) in enumerate(cols):
  ix=i%N;iy=i//N;x=ix-(N-1)/2;y=(H-1)/2-iy
  m=bpy.data.materials.new('1436 calibration swatch '+str(i));m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=rough;b.inputs['IOR'].default_value=ior
  mesh=bpy.data.meshes.new('1436 patch '+str(i));mesh.from_pydata([(x-.48,y-.48,0),(x+.48,y-.48,0),(x+.48,y+.48,0),(x-.48,y+.48,0)],[],[(0,1,2,3)]);mesh.update();ob=bpy.data.objects.new('1436 physical calibration patch '+str(i),mesh);scene.collection.objects.link(ob);mesh.materials.append(m)
  rows.append({'index':i,'linearBaseColor':c,'role':role,'pixelCenterXY':[80+ix*160,60+iy*160]})
 camdata=bpy.data.cameras.new('1436 orthographic calibration camera');camdata.type='ORTHO';camdata.ortho_scale=5.;cam=bpy.data.objects.new('1436 calibration camera',camdata);scene.collection.objects.link(cam);cam.location=(0,0,8);cam.rotation_euler=(0,0,0);scene.camera=cam
 # Orthographic 800x600 vertical coverage 3.75m; outer swatch edges crop
 # slightly but central regions remain inside. Pixel y positions 60,220,
 # 380,540 match the actual orthographic center.
 scene.render.filepath=str(d/'swatches-1436.png');bpy.ops.render.render(scene=scene.name,write_still=True);assert (d/'swatches-1436.png').stat().st_size>5000
 (d/'scene-1436-public.json').write_text(json.dumps({'rows':rows,'renderResolution':[800,600],'roughness':rough,'ior':ior,'stationM':station,'worldLighting':'actual configured dusk scene world plus same SUN','limits':'Isolated physical swatches not actual route render; local geometry/indirect light excluded. Candidate color response only, independent colored swatch validation then actual route holdouts required.'},indent=2));print('1436 actual physical swatches',flush=True)
