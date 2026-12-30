"""Actual source-camera matched raw prior/taper test, exact native cache.
Only existing named Magnolia temporary mesh may change; all material images,
lights, camera settings and other objects fixed across variants."""
import bpy,json,sys,runpy,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
P=Path.cwd();root=P/'quality-pilot-387';s=bpy.context.scene;c=s.camera;assert 'integrated-static-cache'in bpy.data.filepath;args=sys.argv[sys.argv.index('--')+1:];assert len(args)==2 and args[0]in('prior','candidate')and int(args[1])in(72,117);variant,row=args[0],int(args[1]);q=next(q for q in json.load((P/'magnolia-holdout-cameras-private.json').open())if q['row']==row);assert q['role']=='holdout'
before={o.name:(list(o.location),list(o.rotation_euler),list(o.scale),o.hide_render,o.data.name if o.data else None)for o in s.objects};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
s.render.resolution_x=800;s.render.resolution_y=640;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;c.data.lens=36*q['focal']/q['size'][0];c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(np.array(q['nativeFrame']).T@np.diag([1,-1,-1])).to_euler()
s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
if variant=='candidate':layer=runpy.run_path(str(P/'build_magnolia_frozen_taper_2004.py'))['build']()
else:layer=dict(geometryChangedOnlyObject=False,lightsChanged=False,sourceQualified=False)
assert set(before)==set(o.name for o in s.objects);target='solid north context 442978949'
for o in s.objects:
 if o==c:continue
 now=(list(o.location),list(o.rotation_euler),list(o.scale),o.hide_render,o.data.name if o.data else None)
 assert now[:4]==before[o.name][:4]
 if o.name!=target or variant=='prior':assert now==before[o.name]
func=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));bpy.context.view_layer.update();hidden,scope=func['cull'](c);s.render.filepath=str(P/f'magnolia-{variant}-q{row}-actual-private.png');print('actual matched',variant,row,layer,scope,flush=True);bpy.ops.render.render(write_still=True);func['restore'](hidden)
(P/f'magnolia-{variant}-q{row}-actual-audit-private.json').write_text(json.dumps(dict(row=row,variant=variant,layer=layer,camera=dict(location=list(c.location),rotation=list(c.rotation_euler),lens=c.data.lens,resolution=[800,640],samples=24,seed=s.cycles.seed),scope=scope,sceneObjects=len(before),allOtherObjectsAndLightsUnchanged=True),indent=2));print('completed',variant,row,flush=True)
