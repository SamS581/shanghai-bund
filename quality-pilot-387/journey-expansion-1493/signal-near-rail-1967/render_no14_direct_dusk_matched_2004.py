"""Actual matched source pose at fixed original camera; prior/candidate separate.
No geometry/camera/light modification beyond exact source-camera viewpoint."""
import bpy,json,sys,runpy,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
P=Path.cwd();root=P/'quality-pilot-387';s=bpy.context.scene;c=s.camera
assert 'integrated-static-cache' in bpy.data.filepath
args=sys.argv[sys.argv.index('--')+1:];assert len(args)==2 and args[0] in ('prior','candidate') and int(args[1]) in (85,92)
variant=args[0];row=int(args[1]);q=next(q for q in json.load((P/'west-no14-heritage-holdout-cameras-private.json').open())if q['row']==row);assert q['role']=='holdout'
before={o.name:(list(o.location),list(o.rotation_euler),list(o.scale),o.hide_render)for o in s.objects}
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
s.render.resolution_x=840;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;c.data.lens=36*q['focal']/q['size'][0];c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(np.array(q['nativeFrame']).T@np.diag([1,-1,-1])).to_euler()
s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
if variant=='candidate':a=runpy.run_path(str(P/'build_no14_direct_dusk_camera_layer.py'))['build']()
else:a=dict(materials=[],geometryChanged=False,lightsChanged=False)
assert all(o==c or before[o.name]==(list(o.location),list(o.rotation_euler),list(o.scale),o.hide_render)for o in s.objects)
assert set(before)==set(o.name for o in s.objects)
bpy.context.view_layer.update();func=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));hidden,scope=func['cull'](c)
s.render.filepath=str(P/f'no14-{variant}-q{row}-actual-private.png');print('matched actual',row,variant,a,scope,flush=True);bpy.ops.render.render(write_still=True);func['restore'](hidden)
(P/f'no14-{variant}-q{row}-actual-audit-private.json').write_text(json.dumps(dict(row=row,variant=variant,layer=a,camera=dict(location=list(c.location),rotation=list(c.rotation_euler),lens=c.data.lens,resolution=[840,600],samples=24,seed=s.cycles.seed),scope=scope,sceneObjects=len(before),noGeometryOrLightChanges=True),indent=2));print('completed',variant,row,flush=True)
