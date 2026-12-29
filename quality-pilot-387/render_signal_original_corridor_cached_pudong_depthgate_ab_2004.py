"""Actual view test of source-bounded atlas and one unusually misregistered
legacy projection plane. Isolated cached scene only, no mutation of selected
source blends. The geometric depth evidence came from training views."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;c=s.camera
assert 'integrated-static-cache' in bpy.data.filepath
rows=[int(x)for x in sys.argv[sys.argv.index('--')+1:]] or [158,164]
C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-pudong-holdout-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=json.load(open(R/'original-corridor-sixth-pudong-track-visible-depth-audit-private.json'))
name='1965 selected green upper landmark physical planes'
ev=[q for q in D if q.get('object')==name];assert len(ev)>=12 and len({q['row']for q in ev})>=2;z=np.asarray([q['rangeDeltaM']for q in ev]);assert np.median(z)<-300 and (z<-30).sum()>=10
ob=bpy.data.objects[name];assert ob.type=='MESH';priorHidden=ob.hide_render
# Keep the separate measured physical towers and other city geometry intact.
s.render.resolution_x=1100;s.render.resolution_y=700;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
funcs=runpy.run_path(str(root/'cull_signal_original_corridor_camera_region_2004.py'));audit=[]
v=runpy.run_path(str(root/'build_signal_original_corridor_sixth_pudong_skyline_anchor_2004.py'))['build'](0.);print('new bounded source-depth atlas',v,flush=True)
for variant in ('anchor','anchor-depthgate'):
 if variant=='anchor-depthgate':ob.hide_render=True
 for i in rows:
  q=C[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/1100
  hidden,scope=funcs['cull'](c);s.render.filepath=str(R/f'original-corridor-sixth-pudong-{i}-{variant}-actual-private.png');print('render static holdout',variant,i,scope,flush=True);bpy.ops.render.render(write_still=True);funcs['restore'](hidden);audit.append(dict(variant=variant,row=i,scope=scope,legacyOverlayHidden=ob.hide_render))
ob.hide_render=priorHidden
(R/'original-corridor-sixth-pudong-depthgate-ab-audit-private.json').write_text(json.dumps(dict(renders=audit,trainingDepthAudit=dict(rays=len(ev),medianNearDeltaM=float(np.median(z)),nearBy30M=int((z<-30).sum())),limits='Temporary one overlay visibility experiment; independent visual evidence required.'),indent=2))
