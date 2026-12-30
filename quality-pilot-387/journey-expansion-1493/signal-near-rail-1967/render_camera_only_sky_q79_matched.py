"""Matched actual q79 native source-camera sky-only candidate.
Prior exact archived q79 raw and audit are independent; no unsupported local layers.
"""
import bpy,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Euler
P=Path.cwd();root=P/'quality-pilot-387';s=bpy.context.scene;c=s.camera;assert 'integrated-static-cache' in bpy.data.filepath and '-dusk-' in bpy.data.filepath
a=sys.argv[sys.argv.index('--')+1:];assert len(a)==1 and a[0] in ('prior','candidate');variant=a[0]
E=json.load(open(P/'magnolia-face11-prior-q79-actual-audit-private.json'));C=E['camera'];assert E['row']==79 and C['resolution']==[800,640] and C['samples']==24
before={o.name:(list(o.location),list(o.rotation_euler),list(o.scale),o.hide_render,o.data.name if o.data else None) for o in s.objects};assert len(before)==E['sceneObjects']
s.render.resolution_x=800;s.render.resolution_y=640;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;c.data.lens=C['lens'];c.location=Vector(C['location']);c.rotation_euler=Euler(C['rotation'],'XYZ');s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False;assert s.cycles.seed==C['seed']
layer=runpy.run_path(str(P/'build_source_consensus_camera_only_sky.py'))['build']() if variant=='candidate' else dict(worldUnchanged=True)
assert set(before)==set(o.name for o in s.objects)
for o in s.objects:
 if o==c:continue
 assert (list(o.location),list(o.rotation_euler),list(o.scale),o.hide_render,o.data.name if o.data else None)==before[o.name]
f=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));bpy.context.view_layer.update();hidden,scope=f['cull'](c);assert scope==E['scope'];s.render.filepath=str(P/f'CP1367-source-q79-{variant}-actual-private.png');print('actual sky only',variant,layer,flush=True);bpy.ops.render.render(write_still=True);f['restore'](hidden)
(P/f'CP1367-source-q79-{variant}-audit-private.json').write_text(json.dumps(dict(row=79,variant=variant,layer=layer,camera=C,scope=scope,sceneObjects=len(before),geometryAndLightsUnchanged=True,otherObjectsUnchanged=True),indent=2))
